#include <adf.h>
#include "aie_api/aie.hpp"

/**
 * Fused ReLU and split implementation for AIE.
 * Applies the ReLU operation on input buffer and stores the result in two output buffer.
 * @param in Input buffer containing the data to be processed.
 * @param out Output buffer to store the processed data.
 * @tparam T Data type of the elements in the buffers.
 * @tparam N Total number of elements to process.
 * @tparam P Number of elements to process in parallel.
 * @note Parallelism P is limited by memory bandwith of 256bit. P * size(T) <= 256 bit.
 */
template<typename T,
         int N,
         int P>
void relu_split(adf::input_buffer<T> &__restrict in,
                adf::output_buffer<T> &__restrict outa,
                adf::output_buffer<T> &__restrict outb){

    T* __restrict pin = in.data();

    T* __restrict pouta = outa.data();

    for(unsigned i = 0; i < N/(P*2); i++)
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        //relu
        aie::vector<T, P> data = aie::load_v<P>(pin); pin += P;
        aie::store_v(pouta, aie::max<aie::vector<T,P>,T>(data, 0)); pouta +=P;
    }

    T* __restrict poutb = outb.data();

    for(unsigned i=0; i < N/(P*2) ; i++)
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        //relu
        aie::vector<T, P> data = aie::load_v<P>(pin); pin += P;
        aie::store_v(poutb, aie::max<aie::vector<T,P>,T>(data, 0)); poutb +=P;
    }
    
}