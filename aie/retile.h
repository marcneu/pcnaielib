#ifndef _RETILE_H_
#define _RETILE_H_

template<typename T,
         int I>
void retile_4x4_to_4x8(adf::input_buffer<T> &__restrict in,
                       adf::output_buffer<T> &__restrict out);

#endif