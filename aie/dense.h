#ifndef _LINEAR_H_
#define _LINEAR_H_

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

#endif