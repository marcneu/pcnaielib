#ifndef _LINEAR_H_
#define _LINEAR_H_

template<typename T,
         typename U,
         int M,
         int K,
         int N,
         int S>
void dense_MxK_with_KxN(adf::input_buffer<T> &__restrict matA,
                        adf::output_buffer<U> &__restrict matD,
					    const T (&weights)[K*N],
                        const T (&biases)[4*N]);

#endif