import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns


def snp_feature_association_analysis(d_embedding, snp_data, alpha=0.05, top_n=20, plot=True):
    """
    Perform one-to-one association testing between embedding features and SNPs
    with Benjamini-Hochberg multiple testing correction.

    Parameters
    ----------
    d_embedding : pd.DataFrame
        DataFrame with embedding features. Must have 'individual' as key column.
    snp_data : pd.DataFrame
        DataFrame with SNP data. Must have 'individual' as key column.
    alpha : float, default=0.05
        Significance threshold for FDR correction.
    top_n : int, default=20
        Number of top associations to display in heatmap.
    plot : bool, default=True
        Whether to generate heatmap plot.

    Returns
    -------
    results_df : pd.DataFrame
        DataFrame with columns: feature, snp, correlation, p_value,
        fdr_p_value, significant

    Examples
    --------
    >>> results = snp_feature_association_analysis(d_embedding, snp_data)
    >>> print(results.head())
    >>> significant_hits = results[results['significant']].sort_values('fdr_p_value')
    """

    # Validate inputs
    if not isinstance(d_embedding, pd.DataFrame) or not isinstance(snp_data, pd.DataFrame):
        raise TypeError("Both inputs must be pandas DataFrames")

    if 'individual' not in d_embedding.columns or 'individual' not in snp_data.columns:
        raise ValueError("Both DataFrames must have 'individual' column as key")

    # Get feature and SNP columns (exclude 'individual')
    features = [col for col in d_embedding.columns if col != 'individual']
    snps = [col for col in snp_data.columns if col != 'individual']

    if len(features) == 0 or len(snps) == 0:
        raise ValueError("No features or SNPs found after excluding 'individual' column")

    print(f"Testing {len(features)} features × {len(snps)} SNPs = {len(features) * len(snps)} associations...")

    # 1. Perform correlation/association testing for each feature × SNP combination
    results = []

    for feature in features:
        for snp in snps:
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
        alpha=alpha
    )

    results_df['fdr_p_value'] = fdr_corrected_p
    results_df['significant'] = reject

    # 3. Sort by significance
    results_df_sorted = results_df.sort_values('fdr_p_value')

    # Print summary statistics
    n_significant = results_df_sorted['significant'].sum()
    print(f"\nSignificant associations (FDR < {alpha}): {n_significant}")
    print(f"Percentage significant: {100 * n_significant / len(results_df):.2f}%")
    print("\nTop 10 associations:")
    print(results_df_sorted.head(10).to_string(index=False))

    # 4. Generate plot if requested
    if plot:
        # Select top significant associations
        top_results = results_df_sorted[results_df_sorted['significant']].head(top_n)

        if len(top_results) > 0:
            # Create pivot table for heatmap
            pivot_data = top_results.pivot_table(
                index='feature',
                columns='snp',
                values='correlation',
                fill_value=0
            )

            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_data, cmap='RdBu_r', center=0,
                        cbar_kws={'label': 'Pearson r'}, annot=True, fmt='.2f')
            plt.title(f'Top {len(top_results)} Significant Associations')
            plt.xlabel('SNP')
            plt.ylabel('Feature')
            plt.tight_layout()
            plt.show()
        else:
            print(f"No significant associations found at FDR < {alpha}. No heatmap generated.")

    return results_df_sorted

# Usage example:
# results = snp_feature_association_analysis(d_embedding, snp_data)
# results_sig = results[results['significant']]
