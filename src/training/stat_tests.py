from scipy.stats import ttest_rel, wilcoxon

def paired_t_test(x, y):
    stat, p = ttest_rel(x, y)
    return stat, p

def wilcoxon_signed_rank(x, y):
    stat, p = wilcoxon(x, y)
    return stat, p
