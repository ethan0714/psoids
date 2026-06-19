# Eval Accuracy + Eval Loss Summary (K=50, K=100)

資料來源：`best_metrics_K50_K100_all_breakdown.csv`

收斂速度定義：`Convergence Speed (0.9 Acc)` = `eval_accuracy` 首次達到 `0.9` 的 round；未達標記為 `Not reached (<=200)`。

## K=50

| Distribution | Method | Percentage | Eval Accuracy (Best) | Eval Loss (Best) | Convergence Speed (0.9 Acc) |
| ------------ | ------ | ---------- | -------------------- | ---------------- | --------------------------- |
| IID          | Random | 0.1        | 0.971021             | 0.083616         | Round 4                     |
| IID          | Random | 0.25       | 0.970404             | 0.083828         | Round 5                     |
| IID          | Random | 0.5        | 0.970632             | 0.083799         | Round 5                     |
| IID          | Random | 0.75       | 0.970728             | 0.083601         | Round 5                     |
| IID          | Random | 1          | 0.970428             | 0.084692         | Round 5                     |
| IID          | PSO    | 0.1        | 0.972736             | 0.080842         | Round 5                     |
| IID          | PSO    | 0.25       | 0.972073             | 0.078728         | Round 5                     |
| IID          | PSO    | 0.5        | 0.971738             | 0.082826         | Round 5                     |
| IID          | PSO    | 0.75       | 0.971155             | 0.082650         | Round 5                     |
| IID          | PSO    | 1          | 0.970685             | 0.083031         | Round 5                     |
| Non-IID      | Random | 0.1        | 0.947043             | 0.180756         | Round 50                    |
| Non-IID      | Random | 0.25       | 0.944941             | 0.189819         | Round 44                    |
| Non-IID      | Random | 0.5        | 0.942713             | 0.181248         | Round 87                    |
| Non-IID      | Random | 0.75       | 0.907566             | 0.238556         | Round 162                   |
| Non-IID      | Random | 1          | 0.875964             | 0.310049         | Not reached (<=200)         |
| Non-IID      | PSO    | 0.1        | 0.859270             | 0.399029         | Not reached (<=200)         |
| Non-IID      | PSO    | 0.25       | 0.947192             | 0.205479         | Round 36                    |
| Non-IID      | PSO    | 0.5        | 0.942631             | 0.192710         | Round 23                    |
| Non-IID      | PSO    | 0.75       | 0.948647             | 0.195270         | Round 18                    |
| Non-IID      | PSO    | 1          | 0.943785             | 0.195845         | Round 30                    |

## K=100

| Distribution | Method | Percentage | Eval Accuracy (Best) | Eval Loss (Best) | Convergence Speed (0.9 Acc) |
| ------------ | ------ | ---------- | -------------------- | ---------------- | --------------------------- |
| IID          | Random | 0.1        | 0.969686             | 0.084304         | Round 5                     |
| IID          | Random | 0.25       | 0.969368             | 0.084184         | Round 5                     |
| IID          | Random | 0.5        | 0.969452             | 0.083904         | Round 5                     |
| IID          | Random | 0.75       | 0.969290             | 0.083381         | Round 5                     |
| IID          | Random | 1          | 0.969272             | 0.083702         | Round 5                     |
| IID          | PSO    | 0.1        | 0.971389             | 0.081140         | Round 5                     |
| IID          | PSO    | 0.25       | 0.971099             | 0.082494         | Round 5                     |
| IID          | PSO    | 0.5        | 0.970944             | 0.078262         | Round 5                     |
| IID          | PSO    | 0.75       | 0.971111             | 0.077267         | Round 5                     |
| IID          | PSO    | 1          | 0.970317             | 0.082999         | Round 6                     |
| Non-IID      | Random | 0.1        | 0.703072             | 1.252079         | Not reached (<=200)         |
| Non-IID      | Random | 0.25       | 0.717355             | 1.125536         | Not reached (<=200)         |
| Non-IID      | Random | 0.5        | 0.737357             | 1.170615         | Not reached (<=200)         |
| Non-IID      | Random | 0.75       | 0.745734             | 1.079584         | Not reached (<=200)         |
| Non-IID      | Random | 1          | 0.904793             | 0.296547         | Round 157                   |
| Non-IID      | PSO    | 0.1        | 0.935278             | 0.214752         | Round 127                   |
| Non-IID      | PSO    | 0.25       | 0.940027             | 0.216191         | Round 87                    |
| Non-IID      | PSO    | 0.5        | 0.944404             | 0.219220         | Round 59                    |
| Non-IID      | PSO    | 0.75       | 0.937408             | 0.216912         | Round 98                    |
| Non-IID      | PSO    | 1          | 0.911798             | 0.232499         | Round 154                   |
