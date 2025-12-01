#include <adf.h>
#include "aie_api/aie.hpp"

/**
 * ReLU activation function implementation for AIE.
 * Applies the ReLU operation on input buffer and stores the result in output buffer.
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
void relu(adf::input_buffer<T>  &__restrict in,
          adf::output_buffer<T> &__restrict out){

    const T* __restrict pin = in.data();
    T* __restrict pout = out.data();

    for(unsigned i=0; i<N/P;i++)
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        aie::vector<T, P> in_temp = aie::load_v<P>(pin); pin += P;
        aie::store_v(pout, aie::max<aie::vector<T,P>,T>(in_temp, 0)); pout +=P;
    }

}