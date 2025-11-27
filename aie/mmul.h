#ifndef _MMUL_H
#define _MMUL_H

#include <adf.h>

template<typename T,
         int M,
         int K,
         int N>
void mmul_MxK_with_KxN(adf::input_buffer<T> &__restrict matA,
                              adf::output_buffer<T> &__restrict matC,
							  const T (&weights)[K*N]);

#endif