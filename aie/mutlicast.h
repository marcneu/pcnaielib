#ifndef _MULTICAST_H_
#define _MULTICAST_H_

template<typename T,
         int NUM_TILES>
void multicast2(adf::input_buffer<T> &__restrict in,
                adf::output_buffer<T> &__restrict outa,
                adf::output_buffer<T> &__restrict outb);

#endif