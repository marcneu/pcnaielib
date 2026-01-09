#ifndef UNPACK_H_
#define UNPACK_H_

template<typename T,
         int PLIO_WIDTH,
         int FEATURE_WIDTH,
         int F,
         int II>
void unpack(hls::stream<ap_axiu<PLIO_WIDTH,0,0,0>> &plio,
            hls::stream<array<T,F>> &stream) {
    for(int ii = 0; ii < II; ii++) {
        #pragma HLS pipeline II=1 rewind
        ap_axiu<PLIO_WIDTH,0,0,0> input;
        plio >> input;
        array<T,F> output;
        for(int f = 0; f < F; f++) {
            output[f].range(FEATURE_WIDTH-1,0) = input.data.range(FEATURE_WIDTH*(f+1)-1,FEATURE_WIDTH*f);
        }
        stream << output;
    }
}

template<typename T,
         int PLIO_WIDTH,
         int FEATURE_WIDTH,
         int F,
         int PAR,
         int II>
void unpack(hls::stream<ap_axiu<PLIO_WIDTH,0,0,0>> plio[PAR],
            hls::stream<array<T,F>> stream[PAR]) {
    for(int ii = 0; ii < II; ii++) {
        #pragma HLS pipeline II=1 rewind
        for(int p = 0; p < PAR; p++) {
            ap_axiu<PLIO_WIDTH,0,0,0> input;
            plio[p] >> input;
            array<T,F> output;
            for(int f = 0; f < F; f++) {
                output[f].range(FEATURE_WIDTH-1,0) = input.data.range(FEATURE_WIDTH*(f+1)-1,FEATURE_WIDTH*f);
            }
            stream[p] << output;
        }
    }
}

#endif