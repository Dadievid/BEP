import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import mygene
import gseapy as gp
from kneed import KneeLocator
from numpy import log10, arange, abs, floor, ceil, logspace, array, arange, histogram_bin_edges, concatenate
import numpy as np


def plot_manhattan(results: pd.DataFrame, cutoff = 0.05):
    manhattan_plot_dataframe = results.copy()

    # split SNP string "chr:pos"
    manhattan_plot_dataframe[["chr", "pos"]] = manhattan_plot_dataframe["snp"].str.split(":", expand=True)
    manhattan_plot_dataframe["chr"] = manhattan_plot_dataframe["chr"].astype(int)
    manhattan_plot_dataframe["pos"] = manhattan_plot_dataframe["pos"].astype(int)

    # -log10(p)
    manhattan_plot_dataframe["mlog10p"] = -log10(manhattan_plot_dataframe["pvalue"])
    manhattan_plot_dataframe = manhattan_plot_dataframe.sort_values(["chr", "pos"])

    chrom_lengths = manhattan_plot_dataframe.groupby("chr")["pos"].max().sort_index()

    offsets = {}
    offset = 0

    for chrom in chrom_lengths.index:
        offsets[chrom] = offset
        offset += chrom_lengths[chrom]

    manhattan_plot_dataframe["genomic_pos"] = manhattan_plot_dataframe["pos"] + manhattan_plot_dataframe["chr"].map(
        offsets)
    chrom_centers = manhattan_plot_dataframe.groupby("chr")["genomic_pos"].mean()

    plt.figure(figsize=(12, 5))
    biggest_pval = results[results["significant"] == True]["pvalue"].max()
    plt.axhline(y=-log10(biggest_pval),color="red",linestyle="--")
    for i, chrom in enumerate(sorted(manhattan_plot_dataframe["chr"].unique())):
        sub = manhattan_plot_dataframe[manhattan_plot_dataframe["chr"] == chrom]

        plt.scatter(
            sub["genomic_pos"],
            sub["mlog10p"],
            s=5,
            alpha=0.7
        )

    plt.xticks(
        list(chrom_centers.values),
        list(chrom_centers.index)
    )

    plt.xlabel("Chromosome")
    plt.ylabel("-log10(p-value)")
    plt.title("Manhattan plot (genomic position)")
    plt.tight_layout()
    plt.show()

def plot_significance(results: pd.DataFrame):
    n_sig = results["significant"].sum()
    n_non_sig = len(results) - n_sig
    labels = ["Significant", "Not significant"]
    values = [n_sig, n_non_sig]

    plt.figure()
    plt.bar(labels, values)

    # add count labels on top of bars
    for i, v in enumerate(values):
        plt.text(i, v, str(v), ha="center", va="bottom")

    plt.ylabel("Count")
    plt.title("Significant vs Non-significant results")

def plots_per_lf(results: pd.DataFrame, alphaUsed = "not specified"):
    perLF_summary = (
        results
        .groupby("LF")["significant"]
        .agg(["sum", "count"])
        .reset_index()
    ).sort_values("sum", ascending=False)
    values = perLF_summary["sum"].values
    print(values)
    plt.figure(figsize=(5, 5))

    bins = arange(values.min(), values.max() + 2) - 0.5
    plt.hist(values, bins=bins, edgecolor="black")

    plt.xlabel("Number of significant hits (sum)")
    plt.ylabel("Number of LFs")
    plt.title(f"Distribution of LF significance counts ({alphaUsed})")

    plt.tight_layout()
    plt.show()

def plots_per_snp(results: pd.DataFrame, alphaUsed = "not specified"):
    per_snp_summary = (
        results
        .groupby("snp")["significant"]
        .agg(["sum", "count"])
        .reset_index()
    )
    values = per_snp_summary["sum"].values

    plt.figure(figsize=(5, 5))

    bins = arange(values.min(), values.max() + 2) - 0.5

    plt.hist(values, bins=bins, edgecolor="black")

    plt.xlabel("Number of significant hits (sum)")
    plt.ylabel("Number of SNPs")
    plt.title(f"Distribution of SNPs significance counts ({alphaUsed})")

    plt.tight_layout()
    plt.show()

def most_common_snps(results: pd.DataFrame, snp_amount: int = 1):
    per_snp_summary = (
        results
        .groupby("snp")["significant"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values("sum", ascending=False)
    )

    return per_snp_summary.head(snp_amount)

def total_significant(results: pd.DataFrame):
    return results["significant"].sum()

def duplicate_snps_in_gwas(gwas: pd.DataFrame):
    dup_snps = gwas.index.value_counts()
    dup_snps = dup_snps[dup_snps > 1].index
    return dup_snps


def least_common_snps(results: pd.DataFrame, snp_amount: int = 1):
    per_snp_summary = (
        results
        .groupby("snp")["significant"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values("sum", ascending=True)
    )

    return per_snp_summary.head(snp_amount)

def plot_top_snp_frequencies(
    snp_data: pd.DataFrame,
    top_snps: pd.DataFrame
):
    for snp in top_snps["snp"]:
        plot_snp_frequency(snp_data, snp)

def plot_snp_frequency(snp_dataframe: pd.DataFrame, snp):
    frequencies = (
        snp_dataframe[snp]
        .value_counts()
        .reindex([0, 1, 2], fill_value=0)
    )

    plt.figure(figsize=(6, 4))
    plt.bar(["0/0", "0/1", "1/1"], frequencies)
    plt.xlabel("Genotype")
    plt.ylabel("Frequency")
    plt.title(f"Genotype frequencies for {snp}")
    plt.show()

def get_assoc_genes_from_snp(gwas: pd.DataFrame, snp):
    cur_assoc = gwas.loc[[snp]][["MAPPED_GENE", "IS_UP_OR_DOWN"]]
    return cur_assoc

def get_snp_name(gwas: pd.DataFrame, snp):
    cur_assoc = gwas.loc[[snp]][["SNPS"]]
    return cur_assoc

def get_all_positional_snps_from_gwas(gwas: pd.DataFrame):
    snps = gwas[gwas["IS_UP_OR_DOWN"] == True][["CHR_ID", "CHR_POS"]].drop_duplicates() #33 len
    snps["CHR_POS"] = snps["CHR_POS"].astype(int)
    return snps



def is_trans_effect(gene: str, snp_chromosome: str, snp_location: int, cis_window: int = 1_000_000):
    mg = mygene.MyGeneInfo()
    result = mg.query(gene, scopes="symbol", fields="genomic_pos", species="human")
    hits = result.get("hits", [])
    if not hits:
        raise ValueError(f"Gene '{gene}' not found.")
    pos = hits[0].get("genomic_pos")
    if isinstance(pos, list):  # multi-mapping gene, take first
        pos = pos[0]
    gene_chrom = str(pos["chr"])
    gene_mid = (pos["start"] + pos["end"]) // 2
    if gene_chrom != str(snp_chromosome):
        return True
    return abs(gene_mid - snp_location) > cis_window

def find_functional_genes_for_gwas_positional(results, dxc_dec, gwas, weight_qval = 0.1):
    snps = get_all_positional_snps_from_gwas(gwas=gwas)
    print(weight_qval)
    for snp_full, cur_snp in snps.iterrows():
        chromosome = cur_snp["CHR_ID"]
        snp_location = cur_snp["CHR_POS"]
        most_affected_gene, _ = find_most_affected_gene(results=results, dxc_dec=dxc_dec, snp=snp_full, alpha=weight_qval)
        trans = is_trans_effect(gene=most_affected_gene, snp_chromosome=chromosome, snp_location=snp_location)
        print("===========")
        print(trans)
        print(snp_full)
        print(most_affected_gene)


def find_most_affected_gene(results, dxc_dec, snp, alpha = 0.1):
    lfs_to_check = get_sig_lfs_from_snp_incl_qval(results, snp)
    cur_highest = ("ThisIsNotAGene", 0)
    for _, cur_row in lfs_to_check.iterrows():
        lf = cur_row["LF"]
        qval = cur_row["qvalue"]
        dxc_factor = lf.replace("D_", "DxC_")
        cur_column = dxc_dec[dxc_factor]
        gene_max = cur_column.abs().idxmax()
        loading_max = cur_column.abs().max() #stores negative max as positive
        score = (-np.log10(qval)-2) * loading_max
        #score = alpha * (-np.log10(qval)) + (1-alpha) * loading_max
        if score > cur_highest[1]:
            cur_highest = (gene_max, score)
    return cur_highest





def decode_d_factor(dxc_dec: pd.DataFrame, d_factor, thres = 0.1, useTop = False, top = 10):
    dxc_factor = d_factor.replace("D_", "DxC_")
    cur_column = dxc_dec[dxc_factor]
    if useTop:
        relevant_genes = cur_column.abs().sort_values(ascending=False).head(top)
    else:
        relevant_genes = cur_column.loc[cur_column.abs() > thres]
    relevant_genes = relevant_genes.to_frame()
    return relevant_genes

def all_genes_in_dxc(dxc_dec: pd.DataFrame):
    return dxc_dec.index.values

def all_mapped_genes_in_gwas(gwas: pd.DataFrame):
    return gwas["MAPPED_GENE"].values

def get_sig_lfs_from_snp(results: pd.DataFrame, snp):
    return results.loc[results["snp"] == snp].loc[results["significant"]]["LF"]

def get_sig_lfs_from_snp_incl_qval(results: pd.DataFrame, snp):
    return results.loc[results["snp"] == snp].loc[results["significant"]][["LF", "qvalue"]]

def get_loading_of_gene_from_embedding(dxc_dec: pd.DataFrame, in_gene, d_factor):
    dxc_factor = d_factor.replace("D_", "DxC_")
    return dxc_dec.loc[in_gene["MAPPED_GENE"]][dxc_factor]

def do_genes_overlap_from_snp(results: pd.DataFrame, dxc_dec: pd.DataFrame, gwas: pd.DataFrame, snp, thresDec = 0.1, useTopDec = False, topDec = 10):
    sig_lfs = get_sig_lfs_from_snp(results, snp)
    assoc_genes_lf = []
    for cur_lf in sig_lfs:
        cur_res = decode_d_factor(dxc_dec, cur_lf, thresDec, useTopDec, topDec).index.values
        #assoc_genes_lf.extend(cur_res)
        assoc_genes_lf.append(all_genes_in_dxc(dxc_dec))
    assoc_genes_lf = set(all_genes_in_dxc(dxc_dec))
    assoc_genes_gwas = set(get_assoc_genes_from_snp(gwas, snp)["MAPPED_GENE"].values)
    print(len(assoc_genes_lf & assoc_genes_gwas) == assoc_genes_lf)
    return len(assoc_genes_lf & assoc_genes_gwas) == assoc_genes_lf

def plot_log_hist_abs(data, x_axis, y_axis, title, smallest_exp, logy = False):
    data = array(data)
    data = abs(data)
    min_exp = int(floor(log10(min(data))))
    smallest_exp = smallest_exp * (0-1)
    if min_exp > smallest_exp:
        min_exp = smallest_exp

    bins = logspace(min_exp, 0, num=abs(min_exp) + 1)  # e.g. [1e-3, 1e-2, 1e-1, 1]

    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=bins, edgecolor='black')
    plt.xscale('log')
    if logy:
        plt.yscale('log')
    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.title(title)
    # plt.gca().invert_xaxis()  # optional: shows 1 -> 0.1 -> 0.01 left to right
    plt.show()

def get_all_loadings(dxc_dec: pd.DataFrame):
    return dxc_dec.to_numpy().ravel().tolist()

def get_loadings_for_significance(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, sig: bool):
    all_dxc_genes = all_genes_in_dxc(dxc_dec)
    loadings = []
    for _, cur_res in results[results["significant"] == sig].iterrows():
        cur_genes_gwas_associated = get_assoc_genes_from_snp(gwas=gwas, snp=cur_res["snp"])
        for _, cur_gene_gwas_associated in cur_genes_gwas_associated.iterrows():
            if cur_gene_gwas_associated["MAPPED_GENE"] in all_dxc_genes:
                cur_loading = get_loading_of_gene_from_embedding(dxc_dec, cur_gene_gwas_associated, cur_res["LF"])
                loadings.append(cur_loading)
    return loadings


def plot_log_hist_abs_comparison(data_sig, data_nonsig, x_axis, y_axis, title, smallest_exp, logy=False):
    data_sig = abs(array(data_sig))
    data_nonsig = abs(array(data_nonsig))
    combined = concatenate([data_sig, data_nonsig])

    min_exp = int(floor(log10(combined[combined > 0].min())))
    smallest_exp = smallest_exp * (0 - 1)
    if min_exp > smallest_exp:
        min_exp = smallest_exp

    bins = logspace(min_exp, 0, num=abs(min_exp) + 1)

    plt.figure(figsize=(8, 5))
    plt.hist(
        [data_nonsig, data_sig],
        bins=bins,
        edgecolor='black',
        color=['tab:orange', 'tab:blue'],
        label=['Non-significant', 'Significant'],
    )
    plt.xscale('log')
    if logy:
        plt.yscale('log')
    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.title(title)
    plt.legend()
    plt.show()
def analyze_dxc_loadings_of_significant_genes(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, sig_level="not defined"):
    loadings_of_significant_genes = get_loadings_for_significance(gwas, dxc_dec, results, True)
    loadings_of_nonsignificant_genes = get_loadings_for_significance(gwas, dxc_dec, results, False)

    plot_log_hist_abs_comparison(
        loadings_of_significant_genes, loadings_of_nonsignificant_genes,
        "logarithm of the decoder values", "amount",
        f"Significant vs non-significant loadings (sig: {sig_level})", 12,
    )
    plot_log_hist_abs_comparison(
        loadings_of_significant_genes, loadings_of_nonsignificant_genes,
        "logarithm of the decoder values", "logarithm of the amount",
        f"Significant vs non-significant loadings (sig: {sig_level})", 12, logy=True,
    )
# def analyze_dxc_loadings_of_significant_genes(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, sig_level = "not defined"):
#     #a list of all the genes present in the GWAS
#     all_genes_in_gwas = all_mapped_genes_in_gwas(gwas)
#     #all the genes in the DxC decoder
#     all_dxc_genes = all_genes_in_dxc(dxc_dec)
#     loadings_of_significant_genes = []
#     #for each gene in the results
#     for _, cur_res in results[results["significant"] == True].iterrows():
#         #extract all (1 or 2) genes that are in the GWAS
#         cur_genes_gwas_associated = get_assoc_genes_from_snp(gwas=gwas, snp=cur_res["snp"])
#         #for each of these (1 or 2) genes
#         for _, cur_gene_gwas_associated in cur_genes_gwas_associated.iterrows():
#             if  cur_gene_gwas_associated["MAPPED_GENE"] in all_dxc_genes:
#                 cur_loading = get_loading_of_gene_from_embedding(dxc_dec, cur_gene_gwas_associated, cur_res["LF"])
#                 loadings_of_significant_genes.append(cur_loading)
#     all_loadings = get_all_loadings(dxc_dec)
#     if True:
#         plot_log_hist_abs(loadings_of_significant_genes, "logarithm of the decoder values", "amount", "Significant genes plotted", 12)
#         plot_log_hist_abs(loadings_of_significant_genes, "logarithm of the decoder values", "logarithm of the amount", "Significant genes plotted", 12, True)
#         plot_log_hist_abs(all_loadings, "log value", "amount", "All plotted (not rel)", 12, )
#         plot_log_hist_abs(all_loadings, "log value", "log of amount", "All plotted (not rel)", 12, True)
#     else:
#         plot_log_hist_abs(loadings_of_significant_genes, "logarithm of the decoder values", "amount", "Non-significant genes plotted", 12)
#         plot_log_hist_abs(loadings_of_significant_genes, "logarithm of the decoder values", "logarithm of the amount", "Non-significant genes plotted", 12, True)
#
#     #is in GWAS associated gene  higher LF?

def find_rank_of_gene_in_latent_factor_dxc_decoder(dxc_dec, lf, gene):
    dxc_factor = lf.replace("D_", "DxC_")
    cur_series = dxc_dec[dxc_factor].abs()
    cur_series_sorted = cur_series.sort_values(ascending=False)
    return cur_series_sorted.index.get_loc(gene) + 1


def plot_ranks_of_gwasassoc_gene_in_decoder(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, sig, siglevel, only_functional):
    # all the genes in the DxC decoder
    all_dxc_genes = all_genes_in_dxc(dxc_dec)
    #postition of the truely assoc gene (from the gwas) in the list of dxc_dec for that gene and each associated lf compared to non associated lf
    ranks_to_plot = []
    for _, cur_res in results[results["significant"] == sig].iterrows():
        #extract all (1 or 2) genes that are in the GWAS
        cur_genes = get_assoc_genes_from_snp(gwas=gwas, snp=cur_res["snp"])
        #for each of these (1 or 2) genes
        for _, cur_gwas in cur_genes.iterrows():
            current_gene_from_gwas = cur_gwas["MAPPED_GENE"]
            up_or_down = cur_gwas["IS_UP_OR_DOWN"]
            current_latent_factor = cur_res["LF"]
            if (current_gene_from_gwas in all_dxc_genes) and (up_or_down != only_functional):
                #determine how loaded this gene is for the current relative to all other genes
                ranks_to_plot.append(find_rank_of_gene_in_latent_factor_dxc_decoder(dxc_dec=dxc_dec, gene = current_gene_from_gwas, lf =current_latent_factor))
    plt.hist(ranks_to_plot, bins=20, edgecolor='black')
    plt.xlabel('Rank of the gwas-accociated gene in the dxc decoder')
    plt.ylabel('Frequency')
    if sig and only_functional:
        plt.title(f'Hist of Ranks for functional significant assoc at sig: {siglevel}')
    elif sig:
        plt.title(f'Hist of Ranks for positional significant assoc at sig: {siglevel}')
    elif only_functional:
        plt.title(f'Histof Ranks for functional non-significant assoc at sig: {siglevel}')
    else:
        plt.title(f'Hist of Ranks for positional non-significant assoc at sig: {siglevel}')
    plt.show()


def get_ranks(gwas, dxc_dec, results, sig, only_functional, seperate_on_discovery = True):
    all_dxc_genes = all_genes_in_dxc(dxc_dec)
    ranks = []
    for _, cur_res in results[results["significant"] == sig].iterrows():
        cur_genes = get_assoc_genes_from_snp(gwas=gwas, snp=cur_res["snp"])
        for _, cur_gwas in cur_genes.iterrows():
            gene = cur_gwas["MAPPED_GENE"]
            up_or_down = cur_gwas["IS_UP_OR_DOWN"]
            lf = cur_res["LF"]
            if gene in all_dxc_genes and (up_or_down != only_functional or not seperate_on_discovery):
                ranks.append(find_rank_of_gene_in_latent_factor_dxc_decoder(
                    dxc_dec=dxc_dec, gene=gene, lf=lf))
    return ranks

def plot_ranks_of_gwasassoc_gene_in_decoder_claude_version(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, siglevel, only_functional, n_bins=20):
    """Plot significant (blue) vs non-significant (orange) ranks as dodged bars, log-scaled y-axis."""
    ranks_sig = get_ranks_for_gwasassoc_gene_in_decoder(gwas, dxc_dec, results, True, only_functional)
    ranks_nonsig = get_ranks_for_gwasassoc_gene_in_decoder(gwas, dxc_dec, results, False, only_functional)

    sig_label = 'Significant'
    nonsig_label = 'Non-significant'

    plot_df = pd.DataFrame({
        "rank": ranks_sig + ranks_nonsig,
        "group": [sig_label] * len(ranks_sig) + [nonsig_label] * len(ranks_nonsig),
    })

    fig, ax = plt.subplots()
    sns.histplot(
        data=plot_df,
        x="rank",
        hue="group",
        hue_order=[sig_label, nonsig_label],
        bins=n_bins,
        multiple="dodge",
        palette={sig_label: "tab:blue", nonsig_label: "tab:orange"},
        edgecolor="black",
        ax=ax,
    )

    ax.set_xlabel("Rank of the GWAS-associated gene in the DxC decoder")
    ax.set_ylabel("Frequency")
    mapping_type = "functional" if only_functional else "positional"
    ax.set_title(f"Hist of Ranks for {mapping_type} associations at sig: {siglevel}")
    plt.show()

def get_ranks_for_gwasassoc_gene_in_decoder(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, sig, only_functional):
    """Compute ranks list for one (sig, only_functional) combination, no plotting."""
    all_dxc_genes = all_genes_in_dxc(dxc_dec)
    ranks_to_plot = []
    for _, cur_res in results[results["significant"] == sig].iterrows():
        cur_genes = get_assoc_genes_from_snp(gwas=gwas, snp=cur_res["snp"])
        for _, cur_gwas in cur_genes.iterrows():
            current_gene_from_gwas = cur_gwas["MAPPED_GENE"]
            up_or_down = cur_gwas["IS_UP_OR_DOWN"]
            current_latent_factor = cur_res["LF"]
            if (current_gene_from_gwas in all_dxc_genes) and (up_or_down != only_functional):
                ranks_to_plot.append(
                    find_rank_of_gene_in_latent_factor_dxc_decoder(
                        dxc_dec=dxc_dec, gene=current_gene_from_gwas, lf=current_latent_factor
                    )
                )
    return ranks_to_plot


# def plot_ranks_of_gwasassoc_gene_in_decoder(gwas: pd.DataFrame, dxc_dec: pd.DataFrame, results: pd.DataFrame, siglevel, only_functional, n_bins=20):
#     """Plot significant (blue) vs non-significant (orange) ranks on one combined histogram."""
#     ranks_sig = get_ranks_for_gwasassoc_gene_in_decoder(gwas, dxc_dec, results, True, only_functional)
#     ranks_nonsig = get_ranks_for_gwasassoc_gene_in_decoder(gwas, dxc_dec, results, False, only_functional)
#
#     # shared bin edges so both histograms are directly comparable
#     combined = ranks_sig + ranks_nonsig
#     bins = np.histogram_bin_edges(combined, bins=n_bins)
#
#     plt.hist(ranks_sig, bins=bins, edgecolor='black', alpha=0.6, color='tab:blue', label=f'Significant (p<{siglevel})')
#     plt.hist(ranks_nonsig, bins=bins, edgecolor='black', alpha=0.6, color='tab:orange', label='Non-significant')
#
#     plt.xlabel('Rank of the GWAS-associated gene in the DxC decoder')
#     plt.ylabel('Frequency')
#     mapping_type = 'functional' if only_functional else 'positional'
#     plt.title(f'Hist of Ranks for {mapping_type} associations at sig: {siglevel}')
#     plt.legend()
#     plt.show()

def plot_ancestries():
    ancestries = ['European', 'East Asian', 'African', 'South Asian', 'Arab']
    cases = [22350, 11025, 999, 986, 511]
    controls = [74823, 162608, 1108, 1258, 352]

    x = arange(len(ancestries))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    bars_cases = ax.bar(x - width / 2, cases, width, label='Cases')
    bars_controls = ax.bar(x + width / 2, controls, width, label='Controls', color='orange')

    ax.set_yscale('log')
    ax.set_ylabel('Sample size (log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels(ancestries)
    ax.set_title('GWAS RA cases and controls by ancestry (log scale)')
    ax.legend()
    annotate_bars(ax, bars_cases)
    annotate_bars(ax, bars_controls)

    plt.tight_layout()
    plt.savefig('gwas_ancestry_log_scale.png', dpi=200)
    plt.show()



def annotate_bars(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height * 1.05,  # 5% above bar
            f'{height:,}',
            ha='center',
            va='bottom',
            fontsize=8
        )

def decode_latent_factors(dxc_dec, latent_factors, top = 10, ):
    hit_list = []
    for lf in latent_factors:
        cur_hits = decode_d_factor(dxc_dec=dxc_dec, d_factor=lf, thres=0, useTop=True, top=top)
        hit_list.extend(cur_hits.index.tolist())
    return hit_list

def ora_sig_all_assoc_genes(dxc_dec: pd.DataFrame, results: pd.DataFrame, top=10, alpha_used = "not specified", filter_on_SNP = False, snp = "none"):
    background = all_genes_in_dxc(dxc_dec=dxc_dec)
    if filter_on_SNP:
        sig_lfs = set(results[(results["significant"] == True) & (results["snp"] == snp)]["LF"])
    else:
        sig_lfs = set(results[results["significant"] == True]["LF"])
    # OLD METHOD hit_list = decode_latent_factors(dxc_dec=dxc_dec, latent_factors=sig_lfs, top=top)
    hit_list = select_relevant_genes(dxc_dec=dxc_dec, latent_factors=sig_lfs)
    if len(hit_list) == 0:
        return None
    enr = gp.enrich(
        gene_list=hit_list,
        gene_sets='KEGG_2021_Human',  # or GO_Biological_Process_2023, MSigDB_Hallmark, etc.
        background=background,
        outdir=None,
        verbose=True
    )
    # print("=============================")
    # print("Current alpha: " + alpha_used)
    # print(enr.results.sort_values('Adjusted P-value').head(30)[["Term", "Adjusted P-value", "Odds Ratio", "Combined Score"]])
    return enr.results.sort_values('Adjusted P-value')


def select_relevant_genes(dxc_dec, latent_factors):
    all_relevant = []
    for lf in latent_factors:
        dxc_factor = lf.replace("D_", "DxC_")
        all_relevant.extend(select_relevant_genes_from_loadings(dxc_dec[dxc_factor]))
    return all_relevant

def select_relevant_genes_from_loadings(loadings_for_this_dxc_factor, plot: bool = False, factor_label: str = ""):
    values = loadings_for_this_dxc_factor.values
    idx    = loadings_for_this_dxc_factor.index.to_numpy()
    sorted_pos  = np.argsort(np.abs(values))[::-1]
    sorted_vals = np.abs(values[sorted_pos])
    x    = np.arange(len(sorted_vals))
    knee = KneeLocator(x, sorted_vals, S=1.5, curve="convex", direction="decreasing")
    cutoff = knee.knee
    if cutoff is None:
        return idx[sorted_pos]
    return idx[sorted_pos[:cutoff]]

def analyze_pvals_ora(snp_data, dxc_dec, results, alpha_used ="not specified"):
    padj = plot_location_of_ra(snp_data, dxc_dec, results, alpha_used)
    count = np.sum(np.array(padj) < 0.05)
    return count

#TODO get the P-value of RA, get a percentage for which it is < 0.01
def plot_location_of_ra(snp_data, dxc_dec, results, alpha_used ="not specified"):
    ranks = []
    adjusted_pvalues = []
    libs = gp.get_library(name='KEGG_2021_Human')
    print(len(libs))
    for cur_snp in snp_data.columns:
        ora_res = ora_sig_all_assoc_genes(dxc_dec=dxc_dec, results=results, alpha_used="0.01", filter_on_SNP=True,snp=cur_snp)
        if ora_res is None:
            continue
        row_number = ora_res.index[ora_res["Term"] == "Rheumatoid arthritis"][0]
        ranks.append(row_number)
        adjusted_pvalues.append(
            ora_res.loc[
                ora_res["Term"] == "Rheumatoid arthritis",
                "Adjusted P-value"
            ].iloc[0]
        )
    plt.figure(figsize=(5, 5))

    bins = np.arange(0, 322, 10) - 0.01
    plt.hist(ranks, bins=bins, edgecolor="black")

    plt.xlabel("Position of the RA pathway in the GSEA")
    plt.ylabel("Number of SNPS that have this position")
    plt.title(f"RA Pathway Rank in ORA of LF-Decoded Gene Sets\nper SNP (α = {alpha_used})")

    plt.tight_layout()
    plt.show()
    return adjusted_pvalues
