import pandas as pd
import data_loading as dl
from limix_testing import run_lmm_scan
import matplotlib.pyplot as plt
import seaborn as sns
import plot_creation as cp
import numpy as np
from scipy.stats import mannwhitneyu

from plot_creation import ora_sig_all_assoc_genes

pd.set_option('display.expand_frame_repr', False)
pd.set_option("display.max_columns", 15)

snp_data, d_embedding, kinship_matrix, covariates, gwas = dl.prepare_data()
dxc_dec, _ = dl.load_decoders()


results0000001 = pd.read_parquet("lmm_results0.000001.parquet")
results00001 = pd.read_parquet("lmm_results0.0001.parquet")
results0001 = pd.read_parquet("lmm_results0.001.parquet")
results001 = pd.read_parquet("lmm_results0.01.parquet")
results005 = pd.read_parquet("lmm_results0.05.parquet")
#results = run_lmm_scan(snp_data, d_embedding, kinship_matrix, covariates)
#results.to_parquet("lmm_results.parquet")
# cp.plot_significance(results0001)
# cp.plots_per_lf(results0001, 0.001)
# cp.plots_per_lf(results001, 0.01)#
# # # # cp.plot_manhattan(results0001, 0.05)
# cp.plot_manhattan(results0001, 0.01)
# # cp.plots_per_snp(results0001, 0.001)
# # cp.plots_per_snp(results001, 0.01)
# cp.plots_per_snp(results005, 0.05)
# print(cp.most_common_snps(results00001, 20))
# print(cp.most_common_snps(results0001, 20))
# # print(cp.most_common_snps(results001, 10))
# # print(cp.most_common_snps(results005, 10))
#
# print(cp.plot_top_snp_frequencies(snp_data, most_common_snps(results00001, 20)))
#cp.plot_snp_frequency(snp_data)

# print(total_significant(results0000001))
# print(cp.most_common_snps(results0000001, 20)["sum"].sum())
# #print(cp.plot_top_snp_frequencies(snp_data, most_common_snps(results00001, 20)))
# print(total_significant(results00001))

# print(gwas[gwas.index.isin(set(duplicate_snps_in_gwas(gwas)))])

# print(len(set(duplicate_snps_in_gwas(gwas)).intersection(set(gwas[gwas["IS_UP_OR_DOWN"]].index))))
# print(snp_data.columns)
# true_count = 0
# for curSNP in snp_data.columns:
#     # cp.get_assoc_genes_from_snp(gwas, curSNP)
#     if cp.do_genes_overlap_from_snp(results=results005, dxc_dec=dxc_dec, gwas=gwas, snp=curSNP, thresDec=0.00001):
#         true_count += 1
#     print("=====================================")
# print(true_count)
# # c =0
# for cur in cp.all_mapped_genes_in_gwas(gwas):
#     if cur in all_genes_in_dxc(dxc_dec):
#         c += 1
# # print(c)
print(len(results005[results005["significant"]==True]))
cp.analyze_dxc_loadings_of_significant_genes(gwas=gwas, dxc_dec=dxc_dec, results=results005, sig_level="0.05")
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results005, siglevel = 0.05, dxc_dec=dxc_dec, sig=True, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results005, siglevel = 0.05, dxc_dec=dxc_dec, sig=False, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results005, siglevel = 0.05, dxc_dec=dxc_dec, sig=True, only_functional=False)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results005, siglevel = 0.05, dxc_dec=dxc_dec, sig=False, only_functional=False)
#
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results001, siglevel = 0.01, dxc_dec=dxc_dec, sig=True, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results001, siglevel = 0.01, dxc_dec=dxc_dec, sig=False, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results001, siglevel = 0.01, dxc_dec=dxc_dec, sig=True, only_functional=False)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results001, siglevel = 0.01, dxc_dec=dxc_dec, sig=False, only_functional=False)
#
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results0001, siglevel = 0.001, dxc_dec=dxc_dec, sig=True, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results0001, siglevel = 0.001, dxc_dec=dxc_dec, sig=False, only_functional=True)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results0001, siglevel = 0.001, dxc_dec=dxc_dec, sig=True, only_functional=False)
# # cp.plot_ranks_of_gwasassoc_gene_in_decoder(gwas=gwas, results=results0001, siglevel = 0.001, dxc_dec=dxc_dec, sig=False, only_functional=False)
# cp.plot_ranks_of_gwasassoc_gene_in_decoder_claude_version(gwas=gwas, results=results005, siglevel=0.05, dxc_dec=dxc_dec, only_functional=True)
# ranks_sig = cp.get_ranks(gwas, dxc_dec, results005, sig=True, only_functional=True, seperate_on_discovery = True)
# ranks_nonsig = cp.get_ranks(gwas, dxc_dec, results005, sig=False, only_functional=True, seperate_on_discovery = True)
# print(len(ranks_sig))
# print(len(ranks_nonsig))
# stat, p = mannwhitneyu(ranks_sig, ranks_nonsig, alternative='less')
# print(f"U = {stat}, one-sided p = {p:.4g}")
# print(f"median rank — sig: {np.median(ranks_sig):.1f}, non-sig: {np.median(ranks_nonsig):.1f}")

# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results005, alpha_used="0.05")
# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results001, alpha_used="0.01")
#
# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results005, top = 3, alpha_used="0.05")
# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results001, top = 3, alpha_used="0.01")
#
# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results005, top=1, alpha_used="0.05")
# ora_sig_assoc_genes(dxc_dec=dxc_dec, results=results001, top=1, alpha_used="0.01")
# cp.plot_ancestries()

# print(cp.analyze_pvals_ora(snp_data=snp_data, dxc_dec=dxc_dec, results=results001, alpha_used = "0.01"))
cp.find_functional_genes_for_gwas_positional(results=results001,dxc_dec=dxc_dec,gwas=gwas, weight_qval = 0.01) #alpha is qval weight






