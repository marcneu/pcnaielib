#ifndef LOAD_FROM_BUFFER_H_
#define LOAD_FROM_BUFFER_H_

template<typename T,
         int N,
         int F,
         int II>
static void load_from_buffer(std::array<T, F> buffer[N],
                             hls::stream<std::array<T, F>> &outputStream) {
    std::array<T, F> output;
    for (int ii = 0; ii < II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        for (int f = 0; f < F; f++) {
            output[f] = buffer[ii][f];
        }
        outputStream << output;
    }
}

template<typename T,
         int N,
         int F,
         int II,
         int PAR>
static void load_from_buffer(std::array<T, F> buffer[N],
                             hls::stream<std::array<T, F>> outputStream[PAR]) {
    std::array<T, F> output;
    for (int ii = 0; ii < II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        for (int p = 0; p < PAR; p++) {
            for (int f = 0; f < F; f++) {
                output[f] = buffer[ii * PAR + p][f];
            }
            outputStream[p] << output;
        }
    }
}

#endif