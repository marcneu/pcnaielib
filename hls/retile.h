
/** Loads data from a memory bank with N rows, where each row contains M elements.
 *  Data is loaded on R streaming interfaces which each yield S elements.
 *  For compelte functionality the following conditions must be true:
 * - N,M,R,S % 2 == 0
 * - M % S == 0
 * - N % R == 0
 * - Tested with N = 128, M = 8, R = 4, S = 4
 */
template<typename T,
         int N,
         int M,
         int R,
         int S>
static void retile_rowmajor_NxM_to_RxS(std::array<T, M> buffer[N], 
                                       hls::stream<std::array<T, S>> outputStream[R]) {
    const int II = N * M / (R * S);
    for(int ii = 0; ii < II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        for(int r = 0; r < R; r++) {
            std::array<T,M> datarow = buffer[N/R*r + ii/(M/S)];
            std::array<T, S> output;
            for(int s = 0; s < S; s++) {    
                #pragma HLS unroll
                output[s] = datarow[(ii%(M/S))*S+s];
            }
            outputStream[r] << output;
        }
    }
}