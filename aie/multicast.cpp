#include <adf.h>
#include "aie_api/aie.hpp"

/**
 * Multicast to two buffers.
 * @param in Input buffer
 * @param outa First output buffer
 * @param outb Second output buffer
 * @tparam T Data type
 * @tparam NUM_TILES Number of 4x8 output tiles to process
 */
template<typename T,
         int NUM_TILES>
void multicast2(adf::input_buffer<T> &__restrict in,
                adf::output_buffer<T> &__restrict outa,
                adf::output_buffer<T> &__restrict outb) {
    T* __restrict pin  = in.data();
    T* __restrict pouta = outa.data();
    T* __restrict poutb = outb.data();

    for(unsigned i = 0; i < NUM_TILES; i++)
    chess_flatten_loop
    {
        aie::vector<T, 16> vecA = aie::load_v<16>(pin); 
        pin += 16;
        aie::vector<T, 16> vecB = aie::load_v<16>(pin); 
        pin += 16;
                
        aie::store_v(pouta, vecA); 
        pouta += 16;
        aie::store_v(pouta, vecB); 
        pouta += 16;
    }

    pin  = in.data();

    for(unsigned i = 0; i < NUM_TILES; i++)
    chess_flatten_loop
    {
        aie::vector<T, 16> vecA = aie::load_v<16>(pin); 
        pin += 16;
        aie::vector<T, 16> vecB = aie::load_v<16>(pin); 
        pin += 16;
        
        aie::store_v(poutb, vecA); 
        poutb += 16;
        aie::store_v(poutb, vecB); 
        poutb += 16;
    }
}