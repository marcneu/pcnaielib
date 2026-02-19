#include <adf.h>
#include "aie_api/aie.hpp"

/**
 * Retile data from 4x4 to 4x8 layout
 * @param in Input buffer
 * @param out Output buffer
 * @tparam T Data type
 * @tparam NUM_TILES Number of 4x8 output tiles to process
 */
template<typename T,
         int NUM_TILES>
void retile_4x4_to_4x8(adf::input_buffer<T> &__restrict in,
                       adf::output_buffer<T> &__restrict out) {
    T* __restrict pin = in.data();
    T* __restrict pout = out.data();
    
    for(unsigned i = 0; i < NUM_TILES; i++)
    chess_flatten_loop
    {
        aie::vector<T, 16> vecA = aie::load_v<16>(pin); 
        pin += 16;
        aie::vector<T, 16> vecB = aie::load_v<16>(pin); 
        pin += 16;
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(pout, vecZip.first); 
        pout += 16;
        aie::store_v(pout, vecZip.second); 
        pout += 16;
    }
}

/**
 * Retile data from 4x4 to 4x8 layout
 * @param in Input buffer
 * @param outa First output buffer
 * @param outb Second output buffer
 * @tparam T Data type
 * @tparam NUM_TILES Number of 4x8 output tiles to process
 */
template<typename T,
         int NUM_TILES>
void retile_4x4_to_4x8_multicast2(adf::input_buffer<T> &__restrict in,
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
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(pouta, vecZip.first); 
        pouta += 16;
        aie::store_v(pouta, vecZip.second); 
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
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(poutb, vecZip.first); 
        poutb += 16;
        aie::store_v(poutb, vecZip.second); 
        poutb += 16;
    }
}

/**
 * Retile data from 4x4 to 4x8 layout
 * @param in Input buffer
 * @param outa First output buffer
 * @param outb Second output buffer
 * @param outc Third output buffer
 * @tparam T Data type
 * @tparam NUM_TILES Number of 4x8 output tiles to process
 */
template<typename T,
         int NUM_TILES>
void retile_4x4_to_4x8_multicast3(adf::input_buffer<T> &__restrict in,
                                  adf::output_buffer<T> &__restrict outa,
                                  adf::output_buffer<T> &__restrict outb,
                                  adf::output_buffer<T> &__restrict outc) {
    T* __restrict pin  = in.data();
    T* __restrict pouta = outa.data();
    T* __restrict poutb = outb.data();
    T* __restrict poutc = outc.data();

    for(unsigned i = 0; i < NUM_TILES; i++)
    chess_flatten_loop
    {
        aie::vector<T, 16> vecA = aie::load_v<16>(pin); 
        pin += 16;
        aie::vector<T, 16> vecB = aie::load_v<16>(pin); 
        pin += 16;
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(pouta, vecZip.first); 
        pouta += 16;
        aie::store_v(pouta, vecZip.second); 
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
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(poutb, vecZip.first); 
        poutb += 16;
        aie::store_v(poutb, vecZip.second); 
        poutb += 16;
    }

    pin  = in.data();

    for(unsigned i = 0; i < NUM_TILES; i++)
    chess_flatten_loop
    {
        aie::vector<T, 16> vecA = aie::load_v<16>(pin); 
        pin += 16;
        aie::vector<T, 16> vecB = aie::load_v<16>(pin); 
        pin += 16;
        
        auto vecZip = aie::interleave_zip(vecA, vecB, 4);
        
        aie::store_v(poutc, vecZip.first); 
        poutc += 16;
        aie::store_v(poutc, vecZip.second); 
        poutc += 16;
    }

}