import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns

metadata = pd.read_csv("../DAICCloneTest/CSE30002526LIVI/AMP/raw_data/Zhang2023/Metadata/metadata_clin_donor_singlecell.csv")
id_linking = metadata[["subject_id", "mRNA_run"]]
id_linking = id_linking.rename(columns={"mRNA_run": "individual"})
#format individual according to the BRI-xxx format (ignore repeat samplings for now)
id_linking["individual"] = id_linking["individual"].str[:7]
#format subject_id according to the xxx-xxxx format (ignore repeat samplings for now)
id_linking["subject_id"] = id_linking["subject_id"].str[:8]


snp_data = pd.read_csv("../ishigakidata/Ishigaki_SNPs_filtered_hg38NOHEADER.txt", sep="\t")
#drop all non relevant information
snp_data = snp_data.drop(["#CHROM", "POS", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"], axis='columns')
#Format the snp_data correctly with rows as individuals and colmns as SNPS
snp_data = snp_data.set_index(snp_data.columns[0]).T
snp_data = snp_data.reset_index()
snp_data = snp_data.rename(columns={"index": "subject_id"})
#format subject_id in the xxx-xxxx format
snp_data["subject_id"] = snp_data["subject_id"].str.split("_").str[1].str[:8]
#encode snp numerically
snp_data = snp_data.replace({
    "0/0": 0,
    "0/1": 1,
    "1/1": 2
})
#merge snp_data on subject id to id linking and then throw subjectID away
snp_data = pd.merge(id_linking, snp_data, on="subject_id")
snp_data = snp_data.drop(["subject_id"], axis=1)
print(snp_data.shape)


d_embedding = pd.read_csv("../DAICCloneTest/CSE30002526LIVI/LIVI/inference_0204/inference_0204_D_embedding.tsv", sep="\t")
d_embedding["individual"] = d_embedding["individual"].str[:7]
d_embedding.to_csv("beforeMerge.txt", sep="\t", index=False)
d_embedding = pd.merge(id_linking, d_embedding, on="individual")
print(d_embedding.shape)
d_embedding = d_embedding.drop(["subject_id"], axis=1)

print("In D embedding, but not in SNP data")
dna_set = set(d_embedding["individual"]) - set(snp_data["individual"])
print(dna_set)
print("In SNP data, but not in D embedding")
and_set = set(snp_data["individual"]) - set(d_embedding["individual"])
print(and_set)
to_remove_set = dna_set.union(and_set)
d_embedding = d_embedding[~d_embedding["individual"].isin(to_remove_set)]
snp_data = snp_data[~snp_data["individual"].isin(to_remove_set)]
print(snp_data.shape)
print(d_embedding.shape)

cols = snp_data.columns.difference(["individual"])
snp_data[cols] = snp_data[cols].apply(pd.to_numeric, errors="coerce")
print("Where any bad values found? ",snp_data[cols].isna().any().any())
print(d_embedding.dtypes)
print(snp_data.dtypes)

results = []
count = 0
for feature in d_embedding.columns:
    print(count)
    count += 1
    if feature != 'individual':  # Skip the key column
        for snp in snp_data.columns:
            if snp != 'individual':
                # Get aligned data
                x = d_embedding[feature].values
                y = snp_data[snp].values

                # Pearson correlation with p-value
                corr, p_val = stats.pearsonr(x, y)

                results.append({
                    'feature': feature,
                    'snp': snp,
                    'correlation': corr,
                    'p_value': p_val
                })

# Create results dataframe
results_df = pd.DataFrame(results)

# 2. Apply Benjamini-Hochberg correction
reject, fdr_corrected_p, _, _ = multipletests(
    results_df['p_value'],
    method='fdr_bh',
    alpha=0.25
)

results_df['fdr_p_value'] = fdr_corrected_p
results_df['significant'] = reject

# 3. Sort by significance
results_df_sorted = results_df.sort_values('fdr_p_value')
pd.set_option("display.max_columns", None)
print(f"Significant associations (FDR < 0.25): {results_df_sorted['significant'].sum()}")
print(results_df_sorted.head(10))


df = results_df_sorted.copy()

df["neglog_p"] = -np.log10(df["p_value"])

plt.figure(figsize=(8,6))
plt.scatter(df["correlation"], df["neglog_p"], alpha=0.5)

plt.xlabel("Correlation")
plt.ylabel("-log10(p-value)")
plt.title("Volcano Plot: SNP vs Feature associations")

plt.axvline(0, color="black", linewidth=1)
plt.show()


df[["chr", "pos"]] = df["snp"].str.split(":", expand=True)
df["pos"] = df["pos"].astype(int)
plt.figure(figsize=(10,5))

plt.scatter(df["pos"], -np.log10(df["p_value"]), alpha=0.5)

plt.xlabel("Genomic position")
plt.ylabel("-log10(p-value)")
plt.title("Manhattan-style plot")

plt.show()

top = df.pivot_table(
    index="feature",
    columns="snp",
    values="correlation"
)

sns.heatmap(top, cmap="coolwarm", center=0)
plt.title("Feature × SNP correlations")
plt.show()