#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>

template<typename input_t,
         typename output_t,
		 typename weight_t,
         int M,
         int K,
         int N,
         int S0,
         int SB>
void dense_MxK_with_KxN(adf::input_buffer<input_t> &__restrict in,
                        adf::output_buffer<output_t> &__restrict out,
					    const weight_t (&weights)[K*N],
                        const weight_t (&biases)[4*N]);

template<typename input_t, 
         typename output_t, 
         typename weight_t,
         int M, 
         int K, 
         int N, 
         int SO, 
         int SB>
class dense {
private:
    weight_t (&weights)[K * N];
    weight_t (&biases)[4 * N];

public:
    dense(weight_t (&w)[K * N], weight_t (&b)[4 * N]);

    static void registerKernelClass() {
        REGISTER_FUNCTION(dense::run);
        REGISTER_PARAMETER(weights);
        REGISTER_PARAMETER(biases);
    }

    void run(adf::input_buffer<input_t> &__restrict in,
             adf::output_buffer<output_t> &__restrict out);
};