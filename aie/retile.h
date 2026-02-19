#ifndef _RETILE_H_
#define _RETILE_H_

template<typename T,
         int I>
void retile_4x4_to_4x8(adf::input_buffer<T> &__restrict in,
                       adf::output_buffer<T> &__restrict out);

template<typename T,
         int NUM_TILES>
void retile_4x4_to_4x8_multicast2(adf::input_buffer<T> &__restrict in,
                                  adf::output_buffer<T> &__restrict outa,
                                  adf::output_buffer<T> &__restrict outb);

template<typename T,
         int NUM_TILES>
void retile_4x4_to_4x8_multicast3(adf::input_buffer<T> &__restrict in,
                                  adf::output_buffer<T> &__restrict outa,
                                  adf::output_buffer<T> &__restrict outb,
                                  adf::output_buffer<T> &__restrict outc);

#endif