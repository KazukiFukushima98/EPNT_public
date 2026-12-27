import numpy as np
import symengine as se
from symengine import Symbol
import time
from tytan import *
from pyqubo import Array
from amplify import GurobiClient
from datetime import timedelta
from amplify import Model, VariableGenerator, solve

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

def main():
    print("=" * 60)
    print("Starting optimization problem setup...")
    print("=" * 60)

    from func_218 import symb

    total_start_time = time.time()

    # === Problem Parameters ===
    for cmpnum in range(7, 10):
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




        client = GurobiClient()

        # インストールパスを設定
        # (インストールパスが自動的に検出されない場合に必要)
        client.library_path = "/opt/gurobi1300/linux64/lib/libgurobi130.so"
        # 実行時間を 100 秒に設定
        client.parameters.time_limit = timedelta(seconds=100)
        result = solve(model, client)

        print(result.best)

        import pandas as pd
        import os

        # === After getting result from Gurobi ===
        excel_file = 'gurobi_results_{}_20260115.xlsx'.format(cmpnum)

        import pandas as pd
        import os
        import numpy as np
        solution_subs_dict = {}
        if result.best:
            for i, var in enumerate(original_sym):
                solution_subs_dict[var] = result.best.values[q[i]]

            # Pre-fixed variablesも追加
            for var_name, value in pre_fixed_vars.items():
                for s in sym:
                    if str(s) == var_name:
                        solution_subs_dict[s] = value
                        break

        # Sheet 1: Summary
        solution_data = {
            'n': cmpnum,
            'cmp': cmp,
            'MDcmp': MDcmp,
            'Total_Vars': len(original_sym),
            'Time_sec': result.execution_time.total_seconds(),
            'Objective': result.best.objective,
            'Status': 'Optimal' if result.best else 'Infeasible',
            "penalty": penalty,
            'Notes': ''
        }

        # Sheet 2: Solution Details
        solution_details = []
        if result.best:
            for i, var in enumerate(original_sym):
                solution_details.append({
                    'n': cmpnum,
                    'Variable': str(var),
                    'Value': result.best.values[q[i]],
                    'Type': 'Binary',
                    'Description': ''
                })

        for var_name, value in pre_fixed_vars.items():
            solution_details.append({
                'n': cmpnum,
                'Variable': var_name,
                'Value': value,
                'Type': 'Fixed',
                'Description': 'Pre-fixed'
            })

        # Sheet 3: Constraint Values
        constraint_values = []

        if result.best:
            # 1. 構造制約: sum(t_list[i::2*num]) - 1 for each branch point
            for i in range(int(2 * num)):
                constraint_expr = sum([t_list[j] for j in range(i, len(t_list), 2 * num)]) - 1
                constraint_value = float(constraint_expr.subs(solution_subs_dict))
                constraint_values.append({
                    'n': cmpnum,
                    'Constraint_Type': f'Structure_branch_{i}',
                    'Expression': f'sum(t_list[{i}::2*num]) - 1',
                    'Value': constraint_value
                })

            # 2. Determinant制約: Mdet * MDET - 1
            det_constraint = Mdet * MDET - 1
            det_value = float(det_constraint.subs(solution_subs_dict))
            constraint_values.append({
                'n': cmpnum,
                'Constraint_Type': 'Determinant',
                'Expression': 'Mdet*MDET - 1',
                'Value': det_value
            })

            # 3. Composition制約: X_sum * X[n] - 1 for each stage
            for n in range(num):
                X_sum = 0.01
                for i in range(cmp):
                    X_sum += Xfin[n] / (2 ** (cmp) - 1) * 2 ** (i) * X_list[i + cmp * n]

                comp_constraint = X_sum * X[n] - 1
                # Stage 1の場合は追加の係数
                if int(n) == int(1):
                    comp_constraint = comp_constraint * (t_24 + t_34 - t_24 * t_34)

                comp_value = float(comp_constraint.subs(solution_subs_dict))
                constraint_values.append({
                    'n': cmpnum,
                    'Constraint_Type': f'Composition_stage_{n}',
                    'Expression': f'X_sum[{n}]*X[{n}] - 1',
                    'Value': comp_value
                })

            # 4. Separator制約
            sep1_constraint = u_IA + u_IB - 1
            sep1_value = float(sep1_constraint.subs(solution_subs_dict))
            constraint_values.append({
                'n': cmpnum,
                'Constraint_Type': 'Separator_I',
                'Expression': 'u_IA + u_IB - 1',
                'Value': sep1_value
            })

            sep2_constraint = u_IIA + u_IIB - 1
            sep2_value = float(sep2_constraint.subs(solution_subs_dict))
            constraint_values.append({
                'n': cmpnum,
                'Constraint_Type': 'Separator_II',
                'Expression': 'u_IIA + u_IIB - 1',
                'Value': sep2_value
            })

        # Sheet 4: Approximation Values
        approximation_values = []

        if result.best:
            # 1. MDET（Determinant approximation）
            mdet_value = float(MDET.subs(solution_subs_dict))
            mdet_det = float(Mdet.subs(solution_subs_dict))
            approximation_values.append({
                'n': cmpnum,
                'Variable_Name': 'MDET',
                'Calculated_Value': mdet_value,
                'Target_Meaning': f'D ≈ 1/det (det={mdet_det:.6f})'
            })

            # 2. X_sum（Composition approximation）for each stage
            for stage_num in range(num):
                X_sum = 0.01
                for i in range(cmp):
                    X_sum += Xfin[stage_num] / (2 ** (cmp) - 1) * 2 ** (i) * X_list[i + cmp * stage_num]

                x_sum_value = float(X_sum.subs(solution_subs_dict))
                f_total = float(X[stage_num].subs(solution_subs_dict))
                approximation_values.append({
                    'n': cmpnum,
                    'Variable_Name': f'X_sum_stage_{stage_num}',
                    'Calculated_Value': x_sum_value,
                    'Target_Meaning': f'1/F_total_stage{stage_num} (F_total={f_total:.2f})'
                })

        # === Save to Excel ===
        df_summary = pd.DataFrame([solution_data])
        df_details = pd.DataFrame(solution_details)
        df_constraints = pd.DataFrame(constraint_values)
        df_approximations = pd.DataFrame(approximation_values)

        if os.path.exists(excel_file):
            with pd.ExcelWriter(excel_file, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                for sheet_name, new_df in [
                    ('Summary', df_summary),
                    ('Solution_Details', df_details),
                    ('Constraint_Values', df_constraints),
                    ('Approximation_Values', df_approximations)
                ]:
                    try:
                        existing_df = pd.read_excel(excel_file, sheet_name=sheet_name)
                        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    except:
                        combined_df = new_df
                    combined_df.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                df_summary.to_excel(writer, sheet_name='Summary', index=False)
                df_details.to_excel(writer, sheet_name='Solution_Details', index=False)
                df_constraints.to_excel(writer, sheet_name='Constraint_Values', index=False)
                df_approximations.to_excel(writer, sheet_name='Approximation_Values', index=False)

        print(f"Results saved to {excel_file}")
if __name__ == "__main__":
    main()