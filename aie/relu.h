#ifndef _RELU_H_
#define _RELU_H_

template<typename T,
         int N,
         int P>
void relu(adf::input_buffer<T>  &__restrict in,
          adf::output_buffer<T> &__restrict out);

#endif