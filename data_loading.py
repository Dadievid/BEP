import pandas as pd
def load_decoders(
        dxc_path = "../DAICCloneTest/CSE30002526LIVI/LIVI/inference_0204/inference_0204_DxC_decoder.tsv",
        c_path = "../DAICCloneTest/CSE30002526LIVI/LIVI/inference_0204/inference_0204_cell-state_decoder.tsv"
):
    dxc = pd.read_csv(dxc_path, sep="\t", index_col = 0)
    dxc.index.name = "gene"
    c = pd.read_csv(c_path, sep="\t")
    return dxc, c

def load_data(
    snp_path="../ishigakidata/Ishigaki_SNPs_filtered_hg38NOHEADER.txt",
    embedding_path="../DAICCloneTest/CSE30002526LIVI/LIVI/inference_0204/inference_0204_D_embedding.tsv",
    kinship_path="../Kinship/kinship_matrix.king",
    kinship_id_path="../Kinship/kinship_matrix.king.id",
    linking_path="../DAICCloneTest/CSE30002526LIVI/AMP/raw_data/Zhang2023/Metadata/metadata_clin_donor_singlecell.csv",
    covariate_path="../DAICCloneTest/CSE30002526LIVI/AMP/processed_data/eQTL/plink_results/AMP-RA.SLE_TOPMed_imputed_hg38.eigenvec",
    gwas_path = "../ishigakidata/ISHIGAKI_RA_GWAS.txt"
):
    snp_data = pd.read_csv(snp_path, sep="\t")
    d_embedding = pd.read_csv(embedding_path, sep="\t")
    kinship_matrix = pd.read_csv(kinship_path, sep="\t", header=None)
    kinship_ids = pd.read_csv(kinship_id_path, sep="\t")
    id_linking = pd.read_csv(linking_path)[["subject_id", "mRNA_run"]]
    covariates = pd.read_csv(covariate_path, sep="\t")
    gwas = pd.read_csv(gwas_path, sep="\t")
    return snp_data, d_embedding, kinship_matrix, kinship_ids, id_linking, covariates, gwas

def format_snp_data(snp_data):
    snp_data = (snp_data.drop(
        ["#CHROM", "POS", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"]
        ,axis='columns')
     .replace({
        "0/0": 0,
        "0/1": 1,
        "1/1": 2
    }).transpose())
    snp_data.columns = snp_data.iloc[0]
    snp_data = snp_data[1:]
    snp_data.index = snp_data.index.str.split("_").str[1].str[:8]
    return snp_data

def format_d_embedding(d_embedding):
    d_embedding["individual"] = (
        d_embedding["individual"]
        .astype(str)
        .str.strip()
    )
    return d_embedding
def format_id_linking(id_linking):
    id_linking = id_linking.rename(columns={"mRNA_run": "individual"})
    id_linking["individual"] = (
        id_linking["individual"]
        .astype(str)
        .str.strip()
    )
    return id_linking

def format_kinship_matrix(kinship_matrix, kinship_ids):
    ids = kinship_ids["IID"].str[:8]
    kinship_matrix.index = ids
    kinship_matrix.columns = ids
    return kinship_matrix

def format_covariates(covariates):
    covariates.index = covariates["IID"].str[:8]
    return covariates.drop(
        columns=["IID", "#FID"]
    )

def format_gwas(gwas):
    gwas.index = gwas["CHR_ID"].astype(str) + ":" + gwas["CHR_POS"].astype(str).str.replace(".0", "", regex=False)
    usefull_gwas_cols = ["REGION", "CHR_ID", "CHR_POS", "MAPPED_GENE", "UPSTREAM_GENE_ID", "DOWNSTREAM_GENE_ID",
                         "UPSTREAM_GENE_DISTANCE", "DOWNSTREAM_GENE_DISTANCE", "SNPS", "SNP_ID_CURRENT",
                         "CONTEXT", "type", "UPDOWNSTREAM_GENE", "ALL_GENE_IDS", "IS_UP_OR_DOWN"]
    gwas["IS_UP_OR_DOWN"] = gwas["UPSTREAM_GENE_DISTANCE"].notna()
    return gwas[usefull_gwas_cols]

def link_data(
    id_linking,
    snp_data,
    d_embedding,
    kinship_matrix,
    covariates,
    gwas
):
    d_embedding_merged = id_linking.merge(d_embedding, on="individual", how="inner").rename(
        columns={"subject_id": "ID"}).set_index("ID").drop(["individual"], axis=1)
    common_ids = d_embedding_merged.index.intersection(snp_data.index)
    d_embedding_merged = d_embedding_merged.loc[common_ids]
    snp_data = snp_data.loc[common_ids]
    kinship_matrix = kinship_matrix.loc[common_ids, common_ids]
    covariates = covariates.loc[common_ids]
    common_snps = gwas.index.intersection(snp_data.columns)
    gwas = gwas.loc[common_snps]
    return snp_data, d_embedding_merged, kinship_matrix, covariates, gwas

def load_prs_data():
    ra_prs = pd.read_csv("../DAICCloneTest/CSE30002526LIVI/AMP/processed_data/PRS/20260415_1456_prs_nohla_pt/prs_outputs/GCST90132222__noHLA_r2_0p1_p_1em4.sscore", sep="\t")
    ra_prs["IID"] = ra_prs["IID"].astype(str).str.extract(r"^(\d+-\d+)")[0]
    print(ra_prs)

def prepare_data():
    (
        snp_data,
        d_embedding,
        kinship_matrix,
        kinship_ids,
        id_linking,
        covariates,
        gwas
    ) = load_data()

    snp_data = format_snp_data(snp_data)
    d_embedding = format_d_embedding(d_embedding)
    id_linking = format_id_linking(id_linking)
    kinship_matrix = format_kinship_matrix(
        kinship_matrix,
        kinship_ids
    )
    covariates = format_covariates(covariates)
    gwas = format_gwas(gwas)

    return link_data(
        id_linking,
        snp_data,
        d_embedding,
        kinship_matrix,
        covariates,
        gwas
    )




