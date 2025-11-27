#include <adf.h>
#include "aie_api/aie.hpp"

template<typename T>
struct derive_k_api {
    static constexpr int K_API = 4;
};

template<>
struct derive_k_api<int8> {
    static constexpr int K_API = 8;
};

template<typename T,
         int M,
         int K,
         int N>
void mmul_MxK_with_KxN(adf::input_buffer<T> &__restrict matA,
                       adf::output_buffer<T> &__restrict matC,
					   const T (&weights)[K*N]){
    
	// 4x8x4 for int8 and 4x4x4 for int16 was used by Till
	const int M_API = 4;
	const int K_API = derive_k_api<T>::K_API;
	const int N_API = 4;

	const int MAT_A_LEN = (M*K);
    const int MAT_B_LEN = (K*N);
    const int MAT_C_LEN = (M*N);
	
    using MMUL = aie::mmul<M_API, K_API, N_API, T, T>;
    
    const T* __restrict pB = weights;
	const T* __restrict pA = matA.data();
    T* __restrict pC = matC.data();

	for (unsigned i = 0; i < (M/M_API); i+=2)
    chess_flatten_loop 
	{
        T * __restrict pC1 = pC + (i * (N/N_API)) * MMUL::size_C;
		T * __restrict pC2 = pC + ((i+1) * (N/N_API)) * MMUL::size_C;
		for (unsigned j = 0; j < (N/N_API); j+=2)
		chess_flatten_loop
		{
			const T * __restrict pA1 = pA + ( i * (K/K_API) + 0) * MMUL::size_A;
			const T * __restrict pA2 = pA + ( (i+1) * (K/K_API) + 0) * MMUL::size_A;
			const T * __restrict pB1 = pB + ( 0 * (N/N_API) + j) * MMUL::size_B;
			const T * __restrict pB2 = pB + ( 0 * (N/N_API) + (j+1)) * MMUL::size_B;
			MMUL C00;
			MMUL C01;
			MMUL C10;
			MMUL C11;

    		aie::vector<T, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
			aie::vector<T, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
			aie::vector<T, MMUL::size_B> B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
			aie::vector<T, MMUL::size_B> B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

			C00.mul(A0, B0);
			C01.mul(A0, B1);
			C10.mul(A1, B0);
			C11.mul(A1, B1);

            for (unsigned k = 0; k < (K/K_API)-1; k++)
			chess_flatten_loop
			{
				A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
				A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
				B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
				B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

                C00.mac(A0, B0);
				C01.mac(A0, B1);
				C10.mac(A1, B0);
				C11.mac(A1, B1);
			}

            aie::store_v(pC1, C00.template to_vector<T>(0)); pC1 +=MMUL::size_C;
			aie::store_v(pC1, C01.template to_vector<T>(0)); pC1 +=MMUL::size_C;
			aie::store_v(pC2, C10.template to_vector<T>(0)); pC2 +=MMUL::size_C;
			aie::store_v(pC2, C11.template to_vector<T>(0)); pC2 +=MMUL::size_C;
		}
	}
}