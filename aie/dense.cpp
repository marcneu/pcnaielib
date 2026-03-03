#include "dense.h"

template<typename T>
struct derive_k_api {
    static constexpr int K_API = 4;
};

template<>
struct derive_k_api<int8> {
    static constexpr int K_API = 8;
};

template<>
struct derive_k_api<uint8> {
    static constexpr int K_API = 8;
};

/**
 * dense layer implementation: Matrix A (MxK) multiplied by Matrix B (KxN) to produce Matrix D (MxN)
 * Internally, this kernel uses tiled matrix multiplication, the tiling depends on the choosen datatypes.
 * @param in Input matrix A buffer
 * @param out Output matrix D buffer
 * @param weights Weights matrix B stored as a tiled 8x4 array.
 * @param biases Biases matrix stored as tiled 4x4 array (broadcasted)
 */
template<typename input_t,
         typename output_t,
		 typename weight_t,
         int M,
         int K,
         int N,
         int SO,
		 int SB>
void dense_MxK_with_KxN(adf::input_buffer<input_t> &__restrict in,
                        adf::output_buffer<output_t> &__restrict out,
					    const weight_t (&weights)[K*N],
                        const weight_t (&biases)[4*N]){
	aie::set_saturation(aie::saturation_mode::saturate);

	// 4x8x4 for int8 and 4x4x4 for int16 was used by Till
	const int M_API = 4;
	const int K_API = derive_k_api<input_t>::K_API;
	const int N_API = 4;
							
	const int MAT_A_LEN = (M*K);
    const int MAT_B_LEN = (K*N);
    const int MAT_D_LEN = (M*N);
	
    using MMUL = aie::mmul<M_API, K_API, N_API, input_t, weight_t>;
    const weight_t* __restrict pC = biases;
    const weight_t* __restrict pB = weights;
	const input_t* __restrict pA = in.data();
    output_t* __restrict pD = out.data();

	for (unsigned i = 0; i < (M/M_API); i+=2)
    chess_flatten_loop 
	{
        output_t * __restrict pD1 = pD + (i * (N/N_API)) * MMUL::size_C;
		output_t * __restrict pD2 = pD + ((i+1) * (N/N_API)) * MMUL::size_C;

		for (unsigned j = 0; j < (N/N_API); j+=2)
		chess_flatten_loop
		{
			//Biases are stored in a 4x4 tiled array format, broadcasted for
			//layer output values. We always load a full 4x4 tile, i.e. 16 elements.
            const weight_t* __restrict pC0 = pC + 16 * j;
            const weight_t* __restrict pC1 = pC + 16 *(j+1);

            MMUL D00;
			MMUL D01;
			MMUL D10;
			MMUL D11;

            D00 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D01 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);
            D10 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D11 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);

			const input_t * __restrict pA1 = pA + ( i * (K/K_API) + 0) * MMUL::size_A;
			const input_t * __restrict pA2 = pA + ( (i+1) * (K/K_API) + 0) * MMUL::size_A;
			const weight_t * __restrict pB1 = pB + ( 0 * (N/N_API) + j) * MMUL::size_B;
			const weight_t * __restrict pB2 = pB + ( 0 * (N/N_API) + (j+1)) * MMUL::size_B;

            for (unsigned k = 0; k < (K/K_API); k++)
			chess_flatten_loop
			{
				auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
				auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
				auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
				auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

                D00.mac(A0, B0);
				D01.mac(A0, B1);
				D10.mac(A1, B0);
				D11.mac(A1, B1);
			}

            aie::store_v(pD1, D00.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD1, D01.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD2, D10.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
			aie::store_v(pD2, D11.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
		}
	}
}


/**
 * dense layer implementation: Matrix A (MxK) multiplied by Matrix B (KxN) to produce Matrix D (MxN)
 * Internally, this kernel uses tiled matrix multiplication, the tiling depends on the choosen datatypes.
 * @param in Input matrix A buffer
 * @param out Output matrix D buffer
 * @param weights Weights matrix B stored as a tiled 8x4 array.
 * @param biases Biases matrix stored as tiled 4x4 array (broadcasted)
 */
template<typename input_t,
         typename output_t,
		 typename weight_t,
         int M,
         int K,
         int N,
         int SO,
		 int SB>
void dense_MxK_with_KxN_default(adf::input_buffer<input_t> &__restrict in,
                                adf::output_buffer<output_t> &__restrict out,
					            const weight_t (&weights)[K*N],
                                const weight_t (&biases)[4*N]){
	aie::set_saturation(aie::saturation_mode::saturate);

	// 4x8x4 for int8 and 4x4x4 for int16 was used by Till
	const int M_API = 4;
	const int K_API = derive_k_api<input_t>::K_API;
	const int N_API = 4;
							
	const int MAT_A_LEN = (M*K);
    const int MAT_B_LEN = (K*N);
    const int MAT_D_LEN = (M*N);
	
    using MMUL = aie::mmul<M_API, K_API, N_API, input_t, weight_t>;
    const weight_t* __restrict pC = biases;
    const weight_t* __restrict pB = weights;
	const input_t* __restrict pA = in.data();
    output_t* __restrict pD = out.data();

	for (unsigned i = 0; i < (M/M_API); i+=2) 
	chess_loop_range(2,)
	{
        output_t * __restrict pD1 = pD + (i * (N/N_API)) * MMUL::size_C;
		output_t * __restrict pD2 = pD + ((i+1) * (N/N_API)) * MMUL::size_C;

		for (unsigned j = 0; j < (N/N_API); j+=2)
		chess_prepare_for_pipelining
		chess_loop_range(2,)
		{
			//Biases are stored in a 4x4 tiled array format, broadcasted for
			//layer output values. We always load a full 4x4 tile, i.e. 16 elements.
            const weight_t* __restrict pC0 = pC + 16 * j;
            const weight_t* __restrict pC1 = pC + 16 *(j+1);

            MMUL D00;
			MMUL D01;
			MMUL D10;
			MMUL D11;

            D00 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D01 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);
            D10 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D11 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);

			const input_t * __restrict pA1 = pA + ( i * (K/K_API) + 0) * MMUL::size_A;
			const input_t * __restrict pA2 = pA + ( (i+1) * (K/K_API) + 0) * MMUL::size_A;
			const weight_t * __restrict pB1 = pB + ( 0 * (N/N_API) + j) * MMUL::size_B;
			const weight_t * __restrict pB2 = pB + ( 0 * (N/N_API) + (j+1)) * MMUL::size_B;

            for (unsigned k = 0; k < (K/K_API); k++)
			chess_prepare_for_pipelining
			chess_loop_range(2,)
			{
				auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
				auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
				auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
				auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

                D00.mac(A0, B0);
				D01.mac(A0, B1);
				D10.mac(A1, B0);
				D11.mac(A1, B1);
			}

            aie::store_v(pD1, D00.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD1, D01.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD2, D10.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
			aie::store_v(pD2, D11.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
		}
	}
}


// --- dense kernel class ---

template<typename input_t, typename output_t, typename weight_t, int M, int K, int N, int SO, int SB,int OPTLVL>
dense<input_t, output_t, weight_t, M, K, N, SO, SB, OPTLVL>::dense(
    weight_t (&w)[K * N], weight_t (&b)[4 * N]) : weights(w), biases(b) {
	aie::set_saturation(aie::saturation_mode::saturate);
}

template<typename input_t, typename output_t, typename weight_t, int M, int K, int N, int SO, int SB,int OPTLVL>
void dense<input_t, output_t, weight_t, M, K, N, SO, SB, OPTLVL>::run_O1(
    adf::input_buffer<input_t> &__restrict in,
    adf::output_buffer<output_t> &__restrict out) {

	const int M_API = 4;
	const int K_API = derive_k_api<input_t>::K_API;
	const int N_API = 4;

	using MMUL = aie::mmul<M_API, K_API, N_API, input_t, weight_t>;
	const weight_t* __restrict pC = biases;
	const weight_t* __restrict pB = weights;
	const input_t* __restrict pA = in.data();
	output_t* __restrict pD = out.data();

	for (unsigned i = 0; i < (M/M_API); i+=2)
	chess_flatten_loop
	{
		output_t * __restrict pD1 = pD + (i * (N/N_API)) * MMUL::size_C;
		output_t * __restrict pD2 = pD + ((i+1) * (N/N_API)) * MMUL::size_C;

		for (unsigned j = 0; j < (N/N_API); j+=2)
		chess_flatten_loop
		{
			const weight_t* __restrict pC0 = pC + 16 * j;
			const weight_t* __restrict pC1 = pC + 16 *(j+1);

			MMUL D00;
			MMUL D01;
			MMUL D10;
			MMUL D11;

			D00 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
			D01 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);
			D10 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
			D11 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);

			const input_t * __restrict pA1 = pA + ( i * (K/K_API) + 0) * MMUL::size_A;
			const input_t * __restrict pA2 = pA + ( (i+1) * (K/K_API) + 0) * MMUL::size_A;
			const weight_t * __restrict pB1 = pB + ( 0 * (N/N_API) + j) * MMUL::size_B;
			const weight_t * __restrict pB2 = pB + ( 0 * (N/N_API) + (j+1)) * MMUL::size_B;

			for (unsigned k = 0; k < (K/K_API); k++)
			chess_flatten_loop
			{
				auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
				auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
				auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
				auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

				D00.mac(A0, B0);
				D01.mac(A0, B1);
				D10.mac(A1, B0);
				D11.mac(A1, B1);
			}

			aie::store_v(pD1, D00.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD1, D01.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD2, D10.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
			aie::store_v(pD2, D11.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
		}
	}
}

template<typename input_t, typename output_t, typename weight_t, int M, int K, int N, int SO, int SB,int OPTLVL>
void dense<input_t, output_t, weight_t, M, K, N, SO, SB, OPTLVL>::run_O0(
    adf::input_buffer<input_t> &__restrict in,
    adf::output_buffer<output_t> &__restrict out) {
	aie::set_saturation(aie::saturation_mode::saturate);

	// 4x8x4 for int8 and 4x4x4 for int16 was used by Till
	const int M_API = 4;
	const int K_API = derive_k_api<input_t>::K_API;
	const int N_API = 4;
							
	const int MAT_A_LEN = (M*K);
    const int MAT_B_LEN = (K*N);
    const int MAT_D_LEN = (M*N);
	
    using MMUL = aie::mmul<M_API, K_API, N_API, input_t, weight_t>;
    const weight_t* __restrict pC = biases;
    const weight_t* __restrict pB = weights;
	const input_t* __restrict pA = in.data();
    output_t* __restrict pD = out.data();

	for (unsigned i = 0; i < (M/M_API); i+=2) 
	chess_loop_range(2,)
	{
        output_t * __restrict pD1 = pD + (i * (N/N_API)) * MMUL::size_C;
		output_t * __restrict pD2 = pD + ((i+1) * (N/N_API)) * MMUL::size_C;

		for (unsigned j = 0; j < (N/N_API); j+=2)
		chess_prepare_for_pipelining
		chess_loop_range(2,)
		{
			//Biases are stored in a 4x4 tiled array format, broadcasted for
			//layer output values. We always load a full 4x4 tile, i.e. 16 elements.
            const weight_t* __restrict pC0 = pC + 16 * j;
            const weight_t* __restrict pC1 = pC + 16 *(j+1);

            MMUL D00;
			MMUL D01;
			MMUL D10;
			MMUL D11;

            D00 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D01 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);
            D10 = MMUL(aie::load_v<MMUL::size_C>(pC0), SB);
            D11 = MMUL(aie::load_v<MMUL::size_C>(pC1), SB);

			const input_t * __restrict pA1 = pA + ( i * (K/K_API) + 0) * MMUL::size_A;
			const input_t * __restrict pA2 = pA + ( (i+1) * (K/K_API) + 0) * MMUL::size_A;
			const weight_t * __restrict pB1 = pB + ( 0 * (N/N_API) + j) * MMUL::size_B;
			const weight_t * __restrict pB2 = pB + ( 0 * (N/N_API) + (j+1)) * MMUL::size_B;

            for (unsigned k = 0; k < (K/K_API); k++)
			chess_prepare_for_pipelining
			chess_loop_range(2,)
			{
				auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
				auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
				auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * (N/N_API);
				auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * (N/N_API);

                D00.mac(A0, B0);
				D01.mac(A0, B1);
				D10.mac(A1, B0);
				D11.mac(A1, B1);
			}

            aie::store_v(pD1, D00.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD1, D01.template to_vector<output_t>(SO)); pD1 +=MMUL::size_C;
			aie::store_v(pD2, D10.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
			aie::store_v(pD2, D11.template to_vector<output_t>(SO)); pD2 +=MMUL::size_C;
		}
	}
}