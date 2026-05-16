import pandas as pd
from mesa.batchrunner import batch_run
from model import MisinformationModel


# Run each of the 16 experimental conditions 30 times; 480 total runs
NUM_REPS = 30

# 2 topologies × 2 credibility distributions × 4 verification costs × NUM_REPS
params = {
    "N": 500,
    "network_type": ["random", "scale_free"],
    "credibility_corr": ["positive", "negative"],
    "verification_cost": [1, 3, 5, 7],
    "mimicry_threshold": 0.15,
    "B0": 6,
    "recovery": 0.5,
    "num_seeds": 5, # about 1% of N
    "seed_placement": "random",
    "max_steps": 200,
    "avg_degree": 6,
    "ba_attachment": 3,
    "c_H": 0.8,
    "c_L": 0.2,
    "cascade_threshold": 0.25,
    "seed": list(range(NUM_REPS)),  # seeds 0–29, one per replicate
}

if __name__ == "__main__":

    results = batch_run(
        MisinformationModel,
        parameters=params,
        max_steps=200,
        number_processes=1,
        data_collection_period=-1,  # only final state per run
        display_progress=True,
    )

    df = pd.DataFrame(results)

    out_path = "batch_results.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} runs to {out_path}")

    # summary
    cascade_rate = (df["share_proportion"] >= params["cascade_threshold"]).mean()
    print(f"\nOverall cascade rate (share >= {params['cascade_threshold']}): "
          f"{cascade_rate:.2%}  ({(df['share_proportion'] >= params['cascade_threshold']).sum()}/{len(df)})")


    print("\nMean share_proportion by condition:")
    print(df.groupby(["network_type", "credibility_corr", "verification_cost"])["share_proportion"].agg(["mean", "std"]).round(3))

    print("\nCascade rate by condition:")
    df["_cascade"] = (df["share_proportion"] >= params["cascade_threshold"]).astype(int)
    print(df.groupby(["network_type", "credibility_corr", "verification_cost"])["_cascade"].mean().unstack("verification_cost").round(2))