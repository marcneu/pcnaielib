#ifndef _SPLIT_H_
#define _SPLIT_H_

template<typename T,
         int N,
         int P>
void split(adf::input_buffer<T> &__restrict in,
           adf::output_buffer<T> &__restrict outa,
           adf::output_buffer<T> &__restrict outb);

#endif