import numpy as np
import symengine as se
from symengine import Symbol
import time
from tytan import *
from pyqubo import Array
from amplify import VariableGenerator, Model, solve, FixstarsClient, DWaveSamplerClient, LeapHybridSamplerClient

import sys


# === Utility Functions ===
def efficient_expand(expr):
    """Efficient expansion of symengine expression"""
    return se.expand(expr)


def simplify_binary_expression(expr):
    """Simplify binary variable exponents (x^n = x for binary variables)"""
    import re
    expr_str = str(expr)
    pattern = r'([a-zA-Z][a-zA-Z0-9_]*)\*\*[1-9][0-9]*'
    simplified_str = re.sub(pattern, r'\1', expr_str)
    result = se.sympify(simplified_str)
    return result


def get_cofactor_matrix(mad):
    """Calculate cofactor matrix"""
    n = mad.shape[0]
    cofactor_list = [[0 for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            minor_list = [[0 for _ in range(n - 1)] for _ in range(n - 1)]
            row_count = 0
            for r in range(n):
                if r != i:
                    col_count = 0
                    for c in range(n):
                        if c != j:
                            minor_list[row_count][col_count] = mad[r, c]
                            col_count += 1
                    row_count += 1

            minor = se.Matrix(minor_list)

            # Substitute symbols for determinant calculation
            count = 0
            for k in range(len(minor[0, :])):
                for l in range(len(minor[:, 0])):
                    if not isinstance(minor[k, l], se.Integer):
                        count += 1
            sy = se.symbols("sy0:" + str(count))
            symdict = {}
            count = 0
            for k in range(len(minor[0, :])):
                for l in range(len(minor[:, 0])):
                    if not isinstance(minor[k, l], se.Integer):
                        symdict[sy[count]] = minor[k, l]
                        minor[k, l] = sy[count]
                        count += 1

            cofactor = ((-1) ** (i + j)) * minor.det()
            cofactor = efficient_expand(cofactor)
            cofactor_list[j][i] = cofactor.subs(symdict)
            cofactor_list[j][i] = efficient_expand(cofactor_list[j][i])

    return se.Matrix(cofactor_list)


def efficient_block_det(A, B, C, D):
    """Calculate determinant of block matrix efficiently"""
    if isinstance(A, se.Matrix):
        A_diag = [A[i, i] for i in range(A.shape[0])]
        B_diag = [B[i, i] for i in range(B.shape[0])]
        C_diag = [C[i, i] for i in range(C.shape[0])]
        D_diag = [D[i, i] for i in range(D.shape[0])]
    else:
        A_diag, B_diag, C_diag, D_diag = A, B, C, D

    det = se.Integer(1)
    for i in range(len(A_diag)):
        block_det = A_diag[i] * D_diag[i] - B_diag[i] * C_diag[i]
        det = det * block_det

    return det


def apply_fixed_vars(expr, fixed_dict):
    """Apply fixed variable substitutions to expression"""
    if fixed_dict:
        return expr.subs(fixed_dict)
    return expr

def pyqubo_to_matrix(qubo_dict, variables):
    n = len(variables)
    var_to_idx = {var: idx for idx, var in enumerate(variables)}
    qubo_matrix = np.zeros((n, n))

    for (var1, var2), value in qubo_dict.items():
        i = var_to_idx[var1]
        j = var_to_idx[var2]
        qubo_matrix[i][j] = value

    return qubo_matrix

def extract_hardware_info(client):
    """
    Extract D-Wave quantum annealer hardware information from Amplify client

    Args:
        client: DWaveSamplerClient instance

    Returns:
        dict: Hardware specifications including qubit count, topology, etc.
    """
    print("\n" + "=" * 80)
    print("D-WAVE QUANTUM ANNEALING HARDWARE INFORMATION")
    print("=" * 80)

    try:
        # Access properties directly from client (Amplify API)
        properties = client.properties

        print("\n[Basic Information]")
        print(f"  Solver Name: {client.solver}")
        print(f"  Available Solvers: {client.solver_names if hasattr(client, 'solver_names') else 'N/A'}")

        print("\n[Hardware Specifications]")
        print(f"  Chip ID: {properties.get('chip_id', 'N/A')}")

        # Handle topology - can be dict or string
        topology = properties.get('topology', {})
        if isinstance(topology, dict):
            topology_type = topology.get('type', 'N/A')
        else:
            topology_type = str(topology)
        print(f"  Topology Type: {topology_type}")

        print(f"  Number of Qubits: {properties.get('num_qubits', 'N/A')}")
        print(f"  Number of Couplers: {properties.get('num_couplers', 'N/A')}")

        # Active qubits may not be available in all versions
        if 'num_active_qubits' in properties:
            print(f"  Number of Active Qubits: {properties.get('num_active_qubits')}")

        print("\n[Annealing Parameters]")
        annealing_time_range = properties.get('annealing_time_range', ['N/A', 'N/A'])
        if isinstance(annealing_time_range, list) and len(annealing_time_range) >= 2:
            print(f"  Annealing Time Range: {annealing_time_range[0]} - {annealing_time_range[1]} µs")
        else:
            print(f"  Annealing Time Range: {annealing_time_range}")

        print("=" * 80 + "\n")

        # Build hardware info dictionary
        hardware_info = {
            'Solver Name': client.solver,
            'Chip ID': properties.get('chip_id', 'Unknown'),
            'Topology Type': topology_type,
            'Number of Qubits': properties.get('num_qubits', 0),
            'Number of Couplers': properties.get('num_couplers', 0),
        }

        # Add optional fields if available
        if 'num_active_qubits' in properties:
            hardware_info['Number of Active Qubits'] = properties.get('num_active_qubits', 0)

        if isinstance(annealing_time_range, list) and len(annealing_time_range) >= 2:
            hardware_info['Annealing Time Range (µs)'] = f"{annealing_time_range[0]} - {annealing_time_range[1]}"

        return hardware_info

    except Exception as e:
        print(f"Error retrieving hardware information: {e}")
        import traceback
        traceback.print_exc()
        return {'Error': str(e)}

def main():
    print("=" * 60)
    print("Starting optimization problem setup...")
    print("=" * 60)

    from func_218 import symb

    total_start_time = time.time()

    # === Problem Parameters ===
    for cmpnum in range(2, 3):
        Species = ["A", "B"]

        num = 2
        MDcmp = cmpnum
        # MDcmp = 2
        cmp = cmpnum

        # === Pre-fixed Variables Configuration ===
        # Specify variables to fix before calculation
        pre_fixed_vars = {"t_21": 0, "t_31": 0, "t_54": 0, "t_64": 0, "t_57": 1, "t_51": 0, "t_38": 1, "t_34": 0}

        print(f"Pre-fixed variables: {len(pre_fixed_vars)}")
        if pre_fixed_vars:
            print("Fixed variables:", pre_fixed_vars)

        # === Generate Symbolic Variables ===
        local, sym, lsum, moji_list = symb(num, Species, MDcmp, cmp)

        # === Apply Pre-fixed Values Early ===
        # Create substitution dictionary for symengine
        fixed_subs_dict = {}

        # Update local dictionary
        for var_name, value in pre_fixed_vars.items():
            if var_name in local:
                local[var_name] = se.Integer(value)
                # Find corresponding symbol in sym
                for s in sym:
                    if str(s) == var_name:
                        fixed_subs_dict[s] = se.Integer(value)
                        break

        # Update sym list
        new_sym = []
        for s in sym:
            if s in fixed_subs_dict:
                new_sym.append(fixed_subs_dict[s])
            else:
                new_sym.append(s)
        sym = new_sym

        # Update lsum lists
        for list_idx in range(len(lsum)):
            new_list = []
            for s in lsum[list_idx]:
                if s in fixed_subs_dict:
                    new_list.append(fixed_subs_dict[s])
                else:
                    new_list.append(s)
            lsum[list_idx] = new_list

        t_list = lsum[0]
        MD_list = lsum[1]
        X_list = lsum[2]

        globals().update(local)

        print(f"Total variables: {len(sym)}")
        print(f"Active variables: {len([s for s in sym if not s.is_Number])}")

        # === Matrix Construction ===
        M = [se.zeros(len(Species))] * num

        # B = [
        #     se.Matrix([[0.6, 0, 0], [0, 0.1, 0], [0, 0, 0.1]]),
        #     se.Matrix([[0.1, 0, 0], [0, 0.6, 0], [0, 0, 0.1]]),
        #     se.Matrix([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.6]])
        # ]
        B = [
            se.Matrix([[0.6, 0], [0, 0.1]]),
            se.Matrix([[0.1, 0], [0, 0.6]])
        ]

        for n in range(num):
            count = 0
            for s in sym[2 * n:2 + 2 * n]:
                M[n] += s * B[count]
                count += 1

        EYE = se.eye(len(Species))

        # === Pressure Matrix ===
        P = [0] * num
        z = len(Species) * num
        for i in range(num):
            P[i] = M[0] * sym[z + 2 * num * i] + (EYE - M[0]) * sym[z + 2 * num * i + 1]
            for n in range(num - 1):
                pp = P[i].row_join(
                    M[n + 1] * sym[z + 2 * num * i + 2 * n + 2] + (EYE - M[n + 1]) * sym[z + 2 * num * i + 2 * n + 3]
                )
                P[i] = pp

        MP = P[0]
        for i in range(num - 1):
            MP = MP.col_join(P[i + 1])

        # Apply fixed values and expand
        MP = apply_fixed_vars(MP, fixed_subs_dict)
        MP = efficient_expand(MP)

        E = se.eye(MP.shape[0])
        E3 = se.eye(2)

        # === Cofactor Matrix ===
        Mad = get_cofactor_matrix(E - MP)

        for i in range(len(Mad[0, :])):
            for j in range(len(Mad[:, 0])):
                Mad[i, j] = apply_fixed_vars(Mad[i, j], fixed_subs_dict)
                Mad[i, j] = simplify_binary_expression(Mad[i, j])

        # === Determinant ===
        Mdet = efficient_block_det(
            efficient_expand(apply_fixed_vars(E3 - P[0][0:2, 0:2], fixed_subs_dict)),
            efficient_expand(apply_fixed_vars(P[0][0:2, 2:4], fixed_subs_dict)),
            efficient_expand(apply_fixed_vars(P[1][0:2, 0:2], fixed_subs_dict)),
            efficient_expand(apply_fixed_vars(E3 - P[1][0:2, 2:4], fixed_subs_dict))
        )
        Mdet = efficient_expand(Mdet)
        Mdet = simplify_binary_expression(Mdet)

        MDfin = 1
        MDET = 0
        for i in range(MDcmp):
            MDET += MDfin / (2 ** (MDcmp) - 1) * 2 ** (i) * MD_list[i]

        # === Inverse Matrix ===
        Minv = Mad * MDET
        for i in range(len(Minv[0, :])):
            for j in range(len(Minv[:, 0])):
                Minv[i, j] = apply_fixed_vars(Minv[i, j], fixed_subs_dict)
                Minv[i, j] = efficient_expand(Minv[i, j])

        # === Flow Calculation ===
        F = se.zeros(len(Species), 3 * (num + 1))
        F_list = [100] * len(Species)
        for i in range(len(Species)):
            F[i, 0] = F_list[i]

        FF = F[:, 0].col_join(se.zeros(2 * (num - 1), 1))


        FT = Minv * FF
        FT = efficient_expand(FT)

        for n in range(num):
            F[:, 1 + 3 * n] = FT[2 * n: 2 * n + len(Species), 0]
            F[:, 1 + 3 * n + 1] = M[n] * F[:, 1 + 3 * n]  # 3に変更
            F[:, 1 + 3 * n + 2] = (EYE - M[n]) * F[:, 1 + 3 * n]

        F = efficient_expand(F)

        ## c = {u_IA: 0, u_IB: 1, u_IIA: 1, u_IIB: 0, t_61: 0, t_24: 1, t_27: 0, t_68: 1, MD_0: 1, MD_1: 1, X_I0: 0, X_I1: 1, X_II0: 0, X_II1: 1}

        # === Objective Function Construction ===
        C = []
        Vl = [100, 50]
        X = []
        for n in range(num):
            X.append(simplify_binary_expression(sum(F[:, 3 * n + 2])))

        Xfin = [0.005, 0.01]

        # Objective terms (cost)
        for n in range(num):
            X_sum = 0.01
            for i in range(cmp):
                X_sum += Xfin[n] / (2 ** (cmp) - 1) * 2 ** (i) * X_list[i + cmp * n]

            Fsubs = []
            for i in range(2):
                F0 = apply_fixed_vars(F[i, 3 * n + 2], fixed_subs_dict)
                F0 = simplify_binary_expression(F0)
                F0_squared = efficient_expand(F0 * F0)
                F0_squared = simplify_binary_expression(F0_squared)
                Fsubs.append(F0_squared)

            D = -(sym[-2 * (num - n) - MDcmp - num * cmp] * (
                    Vl[0] * sym[2 * n] * Fsubs[0] +
                    Vl[1] * sym[2 * n + 1] * Fsubs[1]
            )) * X_sum
            D = apply_fixed_vars(D, fixed_subs_dict)

            if n == 0:
                C.append(efficient_expand(D))
            elif n == 1:
                C.append(efficient_expand(D))

        # === Constraint Terms (as penalty) ===
        # Structure selection constraints
        for i in range(int(2 * num)):
            D = efficient_expand((sum(t_list[i::2 * num]) - 1) ** 2)
            D = apply_fixed_vars(D, fixed_subs_dict)
            C.append(simplify_binary_expression(D))

        # Determinant constraint
        D = efficient_expand(Mdet * MDET - 1)
        D = simplify_binary_expression(D)
        D = efficient_expand(D * D)
        D = simplify_binary_expression(D)
        D = apply_fixed_vars(D, fixed_subs_dict)
        C.append(simplify_binary_expression(D))
        X_sum_list = []

        # Composition constraints
        for n in range(num):
            X_sum = 0.01
            for i in range(cmp):
                X_sum += Xfin[n] / (2 ** (cmp) - 1) * 2 ** (i) * X_list[i + cmp * n]
            X_sum_list.append(X_sum)
            CSD = sym[-2 * (num - n) - MDcmp - num * cmp] * (X_sum * X[n] - 1)
            if int(n) == int(1):
                CSD = CSD * (t_24 + t_34 - t_24 * t_34)
            CSD = efficient_expand(CSD)
            CSD = simplify_binary_expression(CSD)
            CSD = apply_fixed_vars(CSD, fixed_subs_dict)
            D = efficient_expand(CSD * CSD)
            D = simplify_binary_expression(D)
            C.append(D)

        # Separator selection constraints

        C.append(simplify_binary_expression(efficient_expand((u_IA + u_IB - 1) ** 2)))
        C.append(simplify_binary_expression(efficient_expand((u_IIA + u_IIB - 1) ** 2)))
        penalty = 10 ** 7
        # Apply penalty weight to constraint terms
        for i in range(len(C) - num):
            C[i + num] = efficient_expand(C[i + num] * penalty)

        print(f"Objective function terms: {len(C)}")

        setup_time = time.time() - total_start_time
        print(f"Problem setup completed in {setup_time:.2f} seconds")
        print("=" * 60)

        # === Amplify Model Construction ===
        print("Converting to Amplify model...")
        conversion_start = time.time()

        # Create Amplify binary variable

        # Only create variables for non-fixed symbols
        original_sym = []
        for s in sym:
            if not s.is_Number:
                original_sym.append(s)

        # q = Array.create(shape=len(original_sym), name="q", vartype="BINARY")
        gen = VariableGenerator()
        q = gen.array("Binary", len(original_sym))
        # Create substitution dictionary: symengine symbol -> Amplify variable
        subs_dict = {}
        var_idx = 0
        for s in sym:
            if s.is_Number:
                # # Already fixed to integer value
                # subs_dict[str(s)] = int(s)
                continue
            else:
                subs_dict[str(s)] = q[var_idx]
                var_idx += 1

        # Build objective function by substituting Amplify variables
        objective = 0
        # for i, c_expr in enumerate(C):
        #     # objective += c_expr.subs(subs_dict)
        #     c_expr = simplify_binary_expression(c_expr)
        #     c_eval = eval(str(c_expr), subs_dict)
        #     objective += c_eval
        for i, c_expr in enumerate(C):
            # objective += c_expr.subs(subs_dict)
            print(str(i))
            clen = len(c_expr.args)
            if clen < 50:
                cs = simplify_binary_expression(c_expr)
                obj = eval(str(cs), subs_dict)
            else:
                obj = 0
                terms = c_expr.args
                chunk_size = 50
                for i in range(0, len(terms), chunk_size):
                    chunk = terms[i:i + chunk_size]
                    chunk_expr = sum(chunk) if len(chunk) > 1 else chunk[0]
                    cs = simplify_binary_expression(chunk_expr)
                    chunk_obj = eval(str(cs), subs_dict)
                    obj += chunk_obj
                    chunk_num = i // chunk_size + 1
                    if chunk_num % 10 == 0 or i + chunk_size >= len(terms):
                        print("Progress")

            objective += obj
        # objective = eval(str(objective), subs_dict)
        # Create model
        st1 = time.time()
        model = Model(objective)
        ed1 = time.time()
        # qubo_dict, offset = model.to_qubo()

        # variables = list(model.variables)

        # qubo_matrix = pyqubo_to_matrix(qubo_dict, variables)

        # qubo, offset1 = Compile(qubo_matrix).get_qubo()
        # solver = sampler.MIKASAmpler(mode="GPU")

        save_list = []

        shots = 1
        # # Fixstars
        # client = FixstarsClient()
        # client.token = "***"
        client = DWaveSamplerClient()
        # client = LeapHybridSamplerClient()

        client.token = "***"
        # client.token = "***"
        client.solver = "Advantage2_system1.10"
        # client.solver = "Advantage_system6.4"
        client.parameters.num_reads = 100
        # client.parameters.time_limit = 30
        # 必要に応じてトークンを設定

        # client.token = "***" # Kazuki
        # client.parameters.timeout = 1  # タイムアウト設定(ms)
        st = time.time()
        result_list = []
        result_list2 = []
        for _ in range(shots):
            result = solve(model, client)
            print(_)
            if len(result) > 0:
                best_solution = result.best
                energy = best_solution.objective
                # Valuesオブジェクトからリストに変換
                values = q.evaluate(best_solution.values)
                row = {
                    'energy': energy,
                    'values': values,
                    'elapsed_time': ed1 - st1,
                    "shots": shots,
                    "num reads": 1000
                }
                # timing情報を全て追加
                timing_info = result.client_result.info["timing"]
                row.update(timing_info)
                result_list.append(row)
                result_list2.append((values, energy, 0, 0, 0, 0, ed1 - st1))
        ed = time.time()

        import pandas as pd
        import os
        from datetime import datetime

        result_list2.sort(key=lambda x: x[1])

        save_list = []
        save_list.append(result_list2[0][1])

        # 代入辞書を作成
        c = {}
        best_values = result_list2[0][0]

        for idx, var_name in enumerate([str(v) for v in original_sym]):
            var_symbol = se.Symbol(var_name)
            c[var_symbol] = int(best_values[idx])

        print(c)
        df1 = pd.DataFrame({
            "filename": os.path.basename(__file__),
            "date": datetime.now(),
            "n": cmpnum,
            "number of variabes": len(original_sym),
            "total value": -result_list2[0][1],
            "variables result": [c],
            "C0+C1": (C[0]+C[1]).subs(c),
            "const": [[C[i].subs(c) for i in range(2,len(C))]],
            "penalty": penalty,
            "count": count,
            "ratio": count/shots,
        }, index=[0]).T
        print(df1)

        df2 = pd.DataFrame({
            # "base line": 19.9625,
            # "base line * 1.1": 19.9625*1.3,
            "C[0]": C[0].subs(c),
            "C[1]": C[1].subs(c),
            "sep1": "A" if c[u_IA] == 1 else "B" if c[u_IB] == 1 else "miss",
            "sep2": "A" if c[u_IIA] == 1 else "B" if c[u_IIB] == 1 else "miss",
            "Mdet_real": Mdet.subs(c),
            "Mdet_opt": (1/MDET).subs(c),
            "X_sum1_real": X_sum_list[0].subs(c),
            "X_sum1_opt": (1/X[0]).subs(c),
            "X_sum2_real": X_sum_list[1].subs(c),
            "X_sum2_opt": (1 / X[1]).subs(c),
        }, index=[0]).T
        print(df2)

        # df3 = pd.DataFrame({
        #     "shots": int(shots),
        #     "calctime": ed - st,
        #     "calctime/shots": (ed - st)/shots,
        # }, index=[0]).T
        df3 = pd.DataFrame(result.client_result.info.get("timing", {}), index=[0]).T

        df4 = pd.DataFrame(result_list)

        hardware_info = extract_hardware_info(client)
        df5 = pd.DataFrame({
            "Property": list(hardware_info.keys()),
            "Value": list(hardware_info.values())
        })

        with pd.ExcelWriter(r'QA_result_{}_20260126_test.xlsx'.format(cmpnum), engine='openpyxl') as writer:
            df1.to_excel(writer, sheet_name='Basic information', index=True)
            df2.to_excel(writer, sheet_name='Value results', index=True)
            df3.to_excel(writer, sheet_name="time", index=True)
            df4.to_excel(writer, sheet_name="save_list", index=True)
            df5.to_excel(writer, sheet_name="hardware info", index=True)

        print("done")
        time.sleep(30)


if __name__ == "__main__":
    main()