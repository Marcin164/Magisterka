import pandas as pd

logs = pd.concat([pd.read_csv("data/results/exp1/train_log.csv"), pd.read_csv("data/results/exp2/train_log.csv")])
logs = logs[logs["Epoch"] == 2]
runs = logs.groupby(["Dataset", "Model", "Method", "Device"]).agg(
    Seeds=("Seed", "nunique"),
    TrainableParams=("TrainableParams", "first"),
    TrainMinutes=("TrainSeconds", lambda s: s.mean() / 60),
    PeakGB=("PeakGB", "max"),
).reset_index()
runs["Run"] = runs["Model"] + "_" + runs["Method"]

baselines = pd.read_csv("data/results/exp2/baseline_cost.csv")
baselines = baselines.assign(Model="-", Seeds=1, TrainMinutes=baselines["TrainSeconds"] / 60, Run=baselines["Method"])

metrics = pd.concat([pd.read_csv(f"data/results/exp2/metrics_{d}.csv") for d in ["hdfs", "bgl"]])
metrics = metrics[metrics["Scope"] == "all"][["Dataset", "Run", "PR_AUC", "F1"]]

columns = ["Dataset", "Model", "Method", "Device", "Seeds", "TrainableParams", "TrainMinutes", "PeakGB", "MsPerSequence", "PR_AUC", "F1"]
table = pd.concat([runs, baselines]).merge(metrics, on=["Dataset", "Run"], how="left").reindex(columns=columns)
table = table.sort_values(["Dataset", "Method", "Model", "Device"])
table.to_csv("data/results/exp2/cost_table.csv", index=False)
print(table.round(3).to_string(index=False))
