#ifndef STORE_TO_BUFFER_H_
#define STORE_TO_BUFFER_H_

template<typename T,
         int N,
         int F,
         int II>
static void store_to_buffer(hls::stream<std::array<T, F>> &inputStream,
                            std::array<T, F> buffer[N]) {
    std::array<T, F> input;
    for(int ii = 0; ii<II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        inputStream >> input; 
        for(int f = 0; f < F; f++) {
            buffer[ii][f] = input[f];
        }
    }
}

template<typename T,
         int N,
         int F,
         int II,
         int PAR>
static void store_to_buffer(hls::stream<std::array<T, F>> inputStream[PAR],
                            std::array<T, F> buffer[N]) {
    std::array<T, F> input;
    for(int ii = 0; ii<II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        for(int p = 0; p < PAR; p++) {
            inputStream[p] >> input; 
            for(int f = 0; f < F; f++) {
                buffer[ii*PAR + p][f] = input[f];
            }
        }
    }
}

#endif