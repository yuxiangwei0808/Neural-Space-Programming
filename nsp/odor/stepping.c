/* One event, with 128 independent cases per neuron. Compile with -ffp-contract=off. */
typedef double Row[128];

void advance(int n, int steps, int window, int left, int right,
             const int *ptr, const int *src, const double *weight,
             const double *bias, const double *alpha, const Row *input,
             Row *rates, Row *next, Row *total)
{
    for (int t = 0; t < steps; ++t) {
        for (int i = 0; i < n; ++i) {
            Row sum = {0};
            for (int k = ptr[i]; k < ptr[i+1]; ++k)
                for (int b = 0; b < 128; ++b)
                    sum[b] += weight[k] * rates[src[k]][b];
            for (int b = 0; b < 128; ++b) {
                double x = (sum[b] + input[i][b]) + bias[i];
                double clipped = x < 0 ? 0 : x > 1 ? 1 : x;
                double r = rates[i][b];
                next[i][b] = r + alpha[i] * (clipped - r);
            }
        }
        Row *tmp = rates;
        rates = next;
        next = tmp;
        if (t >= steps - window)
            for (int b = 0; b < 128; ++b) {
                total[0][b] += rates[left][b];
                total[1][b] += rates[right][b];
            }
    }
}
