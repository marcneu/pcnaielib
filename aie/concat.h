
#ifndef _CONCAT_H_
#define _CONCAT_H_

template<typename TA,
         typename TB,
         typename TC,
         int NA,
         int NB,
         int PA,
         int PB,
         int SA,
         int SB,
         int SC>
void concat_outer_srs(adf::input_buffer<TA> &__restrict ina,
                      adf::input_buffer<TB> &__restrict inb,
                      adf::output_buffer<TC> &__restrict out);

template<typename TA,
         typename TB,
         typename TC,
         int NA,
         int NB,
         int DA,
         int DB,
         int PA,
         int PB,
         int SA,
         int SB,
         int SC>
void concat_inner_srs(adf::input_buffer<TA> &__restrict ina,
                      adf::input_buffer<TB> &__restrict inb,
                      adf::output_buffer<TC> &__restrict out);

template<typename TA,
         typename TB,
         typename TC,
         typename TD,
         int NA,
         int NB,
         int NC,
         int DA,
         int DB,
         int DC,
         int PA,
         int PB,
         int PC,
         int SA,
         int SB,
         int SC,
         int SD>
void concat_inner_srs(adf::input_buffer<TA> &__restrict ina,
                      adf::input_buffer<TB> &__restrict inb,
                      adf::input_buffer<TC> &__restrict inc,
                      adf::output_buffer<TD> &__restrict out);

#endif