#ifndef PACK_H_
#define PACK_H_

template<typename T,
         int PLIO_WIDTH,
         int FEATURE_WIDTH,
         int F,
         int II>
static void pack(hls::stream<std::array<T, F>>& stream,
                 hls::stream<ap_axiu<PLIO_WIDTH, 0, 0, 0>>& plio) {
    std::array<T, F> features;
    for(int ii = 0; ii < II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        stream >> features;
        ap_axiu<PLIO_WIDTH, 0, 0, 0> output;
        for(int f = 0; f<F; f++) {
            output.data(FEATURE_WIDTH*(f+1)-1,FEATURE_WIDTH*f) = features[f](FEATURE_WIDTH-1, 0);
        }
        output.keep = -1;
        output.strb = -1;
        output.last = (ii == II-1) ? 1 : 0;
        plio << output;
    }
}

template<typename T,
         int PLIO_WIDTH,
         int FEATURE_WIDTH,
         int F,
         int PAR,
         int II>
static void pack(hls::stream<std::array<T, F>> stream[PAR],
                 hls::stream<ap_axiu<PLIO_WIDTH, 0, 0, 0>> plio[PAR]) {
    for(int ii = 0; ii < II; ii++) {
        #pragma HLS PIPELINE II=1 style=flp
        for(int p = 0; p < PAR; p++) {
            std::array<T, F> features;
            stream[p] >> features;
            ap_axiu<PLIO_WIDTH, 0, 0, 0> output;
            for(int f = 0; f<F; f++) {
                output.data(FEATURE_WIDTH*(f+1)-1,FEATURE_WIDTH*f) = features[f](FEATURE_WIDTH-1, 0);
            }
            output.keep = -1;
            output.strb = -1;
            output.last = (ii == II-1) ? 1 : 0;
            plio[p] << output;
        }
    }
}

#endif