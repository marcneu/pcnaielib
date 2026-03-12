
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

/**
 * Tiles a matrix of size (N x M) into blocks of size (TR x TC).
 * Each write outputs X elements spanning complete tile rows.
 * ORDER = true: tiles are output in column-major order
 * ORDER = false: tiles are output in row-major order 
 * Constraints:
 * - N % TR == 0
 * - M % TC == 0  
 * - TR * TC > X >= TC
 * - X % TC == 0
 */
template<typename T,
         int N,
         int M,
         int TR,
         int TC,
         int X,
         bool ORDER>
static void tile_NxM_to_TRxTC(
    std::array<T, M> buffer[N],
    hls::stream<std::array<T, X>>& outputStream)
{
    static_assert(N % TR == 0, "TR must divide N");
    static_assert(M % TC == 0, "TC must divide M");
    static_assert(X >= TC, "X must be at least TC");
    static_assert(X <= TR * TC, "X must be at most tile size");
    static_assert(X % TC == 0, "X must be multiple of TC");

    constexpr int NUM_BLOCK_ROWS = N / TR;
    constexpr int NUM_BLOCK_COLS = M / TC;
    constexpr int ROWS_PER_WRITE = X / TC;
    constexpr int WRITES_PER_BLOCK = TR / ROWS_PER_WRITE;
    constexpr int TOTAL_WRITES = NUM_BLOCK_ROWS * NUM_BLOCK_COLS * WRITES_PER_BLOCK;

    #pragma HLS ARRAY_PARTITION variable=buffer cyclic factor=ROWS_PER_WRITE dim=1

    for (int ii = 0; ii < TOTAL_WRITES; ii++) {
    #pragma HLS PIPELINE II=1 style=flp rewind

        int block_idx = ii / WRITES_PER_BLOCK;
        int write_in_block = ii % WRITES_PER_BLOCK;

        int block_row, block_col;
        if constexpr (ORDER) {
            block_col = block_idx / NUM_BLOCK_ROWS;
            block_row = block_idx % NUM_BLOCK_ROWS;
        } else {
            block_row = block_idx / NUM_BLOCK_COLS;
            block_col = block_idx % NUM_BLOCK_COLS;
        }

        int base_row_in_tile = write_in_block * ROWS_PER_WRITE;
        int col_start = block_col * TC;

        std::array<T, X> output;
        for (int r = 0; r < ROWS_PER_WRITE; r++) {
            #pragma HLS UNROLL
            int global_row = block_row * TR + base_row_in_tile + r;
            std::array<T, M> datarow = buffer[global_row];
            for (int c = 0; c < TC; c++) {
            #pragma HLS UNROLL
                output[r * TC + c] = datarow[col_start + c];
            }
        }
        outputStream << output;
    }
}

/**
 * Tiles a matrix of size (N x M) into blocks of size (TR x TC).
 * Each write outputs X elements spanning complete tile rows.
 * ORDER = true: tiles are output in column-major order
 * ORDER = false: tiles are output in row-major order
 * Constraints:
 * - N % TR == 0
 * - M % TC == 0
 * - TR * TC >= X >= TC
 * - X % TC == 0
 * - TOTAL_WRITES % P == 0
 */
template<typename T,
         int N,
         int M,
         int TR,
         int TC,
         int X,
         bool ORDER,
         int P = 1>
static void tile_NxM_to_TRxTC(
    std::array<T, M> buffer[N],
    hls::stream<std::array<T, X>> outputStreams[P])
{
    static_assert(N % TR == 0,       "TR must divide N");
    static_assert(M % TC == 0,       "TC must divide M");
    static_assert(X >= TC,           "X must be at least TC");
    static_assert(X <= TR * TC,      "X must be at most tile size");
    static_assert(X % TC == 0,       "X must be multiple of TC");

    constexpr int NUM_BLOCK_ROWS   = N / TR;
    constexpr int NUM_BLOCK_COLS   = M / TC;
    constexpr int ROWS_PER_WRITE   = X / TC;
    constexpr int WRITES_PER_BLOCK = TR / ROWS_PER_WRITE;
    constexpr int TOTAL_WRITES     = NUM_BLOCK_ROWS * NUM_BLOCK_COLS * WRITES_PER_BLOCK;

    static_assert(TOTAL_WRITES % P == 0, "P must divide TOTAL_WRITES for balanced interleaving");

    #pragma HLS ARRAY_PARTITION variable=buffer cyclic factor=ROWS_PER_WRITE*P dim=1

    for (int ii = 0; ii < TOTAL_WRITES; ii += P) {
        #pragma HLS PIPELINE II=1 style=flp rewind

        for (int p = 0; p < P; p++) {
            #pragma HLS UNROLL
            int idx = ii + p;

            int block_idx      = idx / WRITES_PER_BLOCK;
            int write_in_block = idx % WRITES_PER_BLOCK;

            int block_row, block_col;
            if constexpr (ORDER) {
                block_col = block_idx / NUM_BLOCK_ROWS;
                block_row = block_idx % NUM_BLOCK_ROWS;
            } else {
                block_row = block_idx / NUM_BLOCK_COLS;
                block_col = block_idx % NUM_BLOCK_COLS;
            }

            int base_row_in_tile = write_in_block * ROWS_PER_WRITE;
            int col_start        = block_col * TC;

            std::array<T, X> output;
            for (int r = 0; r < ROWS_PER_WRITE; r++) {
                #pragma HLS UNROLL
                int global_row = block_row * TR + base_row_in_tile + r;
                std::array<T, M> datarow = buffer[global_row];
                for (int c = 0; c < TC; c++) {
                    #pragma HLS UNROLL
                    output[r * TC + c] = datarow[col_start + c];
                }
            }
            outputStreams[p] << output;
        }
    }
}

/**
 * detiles a stream of blocks back into a matrix of size (N x M).
 * Each read consumes X elements spanning complete tile rows.
 * ORDER = true: tiles arrive in column-major order
 * ORDER = false: tiles arrive in row-major order
 * Constraints: (same as tile_NxM_to_TRxTC)
 * - N % TR == 0
 * - M % TC == 0
 * - TR * TC >= X >= TC
 * - X % TC == 0
 */
template<typename T,
         int N,
         int M,
         int TR,
         int TC,
         int X,
         bool ORDER>
static void detile_TRxTC_to_NxM(
    hls::stream<std::array<T, X>> &inputStream,
    std::array<T, M> buffer[N])
{
    static_assert(N % TR == 0, "TR must divide N");
    static_assert(M % TC == 0, "TC must divide M");
    static_assert(X >= TC, "X must be at least TC");
    static_assert(X <= TR * TC, "X must be at most tile size");
    static_assert(X % TC == 0, "X must be multiple of TC");

    constexpr int NUM_BLOCK_ROWS = N / TR;
    constexpr int NUM_BLOCK_COLS = M / TC;
    constexpr int ROWS_PER_WRITE = X / TC;
    constexpr int WRITES_PER_BLOCK = TR / ROWS_PER_WRITE;
    constexpr int TOTAL_WRITES = NUM_BLOCK_ROWS * NUM_BLOCK_COLS * WRITES_PER_BLOCK;

    #pragma HLS ARRAY_PARTITION variable=buffer cyclic factor=ROWS_PER_WRITE dim=1

    for (int ii = 0; ii < TOTAL_WRITES; ii++) {
        #pragma HLS PIPELINE II=1 style=flp rewind

        int block_idx = ii / WRITES_PER_BLOCK;
        int write_in_block = ii % WRITES_PER_BLOCK;

        int block_row, block_col;
        if constexpr (ORDER) {
            block_col = block_idx / NUM_BLOCK_ROWS;
            block_row = block_idx % NUM_BLOCK_ROWS;
        } else {
            block_row = block_idx / NUM_BLOCK_COLS;
            block_col = block_idx % NUM_BLOCK_COLS;
        }

        int base_row_in_tile = write_in_block * ROWS_PER_WRITE;
        int col_start = block_col * TC;

        std::array<T, X> input;
        inputStream >> input;

        for (int r = 0; r < ROWS_PER_WRITE; r++) {
            #pragma HLS UNROLL
            int global_row = block_row * TR + base_row_in_tile + r;
            for (int c = 0; c < TC; c++) {
                #pragma HLS UNROLL
                buffer[global_row][col_start + c] = input[r * TC + c];
            }
        }
    }
}

/**
 * Detiles P parallel interleaved streams of blocks back into a matrix of size (N x M).
 * Each read consumes X elements spanning complete tile rows.
 * ORDER = true: tiles arrive in column-major order
 * ORDER = false: tiles arrive in row-major order
 * Constraints:
 * - N % TR == 0
 * - M % TC == 0
 * - TR * TC >= X >= TC
 * - X % TC == 0
 * - TOTAL_WRITES % P == 0
 */
template<typename T,
         int N,
         int M,
         int TR,
         int TC,
         int X,
         bool ORDER,
         int P = 1>
static void detile_TRxTC_to_NxM(
    hls::stream<std::array<T, X>> inputStreams[P],
    std::array<T, M> buffer[N])
{
    static_assert(N % TR == 0,       "TR must divide N");
    static_assert(M % TC == 0,       "TC must divide M");
    static_assert(X >= TC,           "X must be at least TC");
    static_assert(X <= TR * TC,      "X must be at most tile size");
    static_assert(X % TC == 0,       "X must be multiple of TC");

    constexpr int NUM_BLOCK_ROWS   = N / TR;
    constexpr int NUM_BLOCK_COLS   = M / TC;
    constexpr int ROWS_PER_WRITE   = X / TC;
    constexpr int WRITES_PER_BLOCK = TR / ROWS_PER_WRITE;
    constexpr int TOTAL_WRITES     = NUM_BLOCK_ROWS * NUM_BLOCK_COLS * WRITES_PER_BLOCK;

    static_assert(TOTAL_WRITES % P == 0, "P must divide TOTAL_WRITES for balanced interleaving");

    #pragma HLS ARRAY_PARTITION variable=buffer cyclic factor=ROWS_PER_WRITE*P dim=1

    for (int ii = 0; ii < TOTAL_WRITES; ii += P) {
        #pragma HLS PIPELINE II=1 style=flp rewind

        for (int p = 0; p < P; p++) {
            #pragma HLS UNROLL
            int idx = ii + p;

            int block_idx      = idx / WRITES_PER_BLOCK;
            int write_in_block = idx % WRITES_PER_BLOCK;

            int block_row, block_col;
            if constexpr (ORDER) {
                block_col = block_idx / NUM_BLOCK_ROWS;
                block_row = block_idx % NUM_BLOCK_ROWS;
            } else {
                block_row = block_idx / NUM_BLOCK_COLS;
                block_col = block_idx % NUM_BLOCK_COLS;
            }

            int base_row_in_tile = write_in_block * ROWS_PER_WRITE;
            int col_start        = block_col * TC;

            std::array<T, X> input;
            inputStreams[p] >> input;

            for (int r = 0; r < ROWS_PER_WRITE; r++) {
                #pragma HLS UNROLL
                int global_row = block_row * TR + base_row_in_tile + r;
                for (int c = 0; c < TC; c++) {
                    #pragma HLS UNROLL
                    buffer[global_row][col_start + c] = input[r * TC + c];
                }
            }
        }
    }
}