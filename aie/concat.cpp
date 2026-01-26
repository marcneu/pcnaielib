#include <adf.h>
#include "aie_api/aie.hpp"

/**
 * Concat for AIE.
 * Concatenates two input buffers along the outer dimensions and stores the result in one output buffer.
 * Use this version for a fused SRS operation.
 * @param ina Input buffer containing the first data to be processed.
 * @param inb Input buffer containing the second data to be processed.
 * @param out Output buffer to store the concatenated data.
 * @tparam TA Data type of the elements in the first input buffer.
 * @tparam TB Data type of the elements in the second input buffer.
 * @tparam TC Data type of the elements in the output buffer.
 * @tparam NA Total number of elements in the first input buffer.
 * @tparam NB Total number of elements in the second input buffer.
 * @tparam PA Number of elements to process in parallel in the first input buffer.
 * @tparam PB Number of elements to process in parallel in the second input buffer.
 * @tparam SA Upshift from first buffer into accumulator.
 * @tparam SB Upshift from second buffer into accumulator.
 * @tparam SC Downshift from accumulator into output buffer.
 * @note Parallelism P is limited by memory bandwith of 256bit. P * size(T) <= 256 bit.. Assumes NA and NB are multiples of P*2.
 */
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
                      adf::output_buffer<TC> &__restrict out){
	aie::set_saturation(aie::saturation_mode::saturate);

    TA* __restrict pina = ina.data();
    TB* __restrict pinb = inb.data();

    TC* __restrict pout = out.data();

    for(unsigned i = 0; i < NA/(PA*2); i++)
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        aie::vector<TA, PA> a1 = aie::load_v<PA>(pina); pina += PA;
        aie::accum<acc48, PA> acc1;
        acc1.from_vector(a1, SA);
        aie::vector<TC,PA> c1 = aie::to_vector<TC>(acc1, SC);
        aie::store_v(pout, c1); pout +=PA;

        aie::vector<TA, PA> a2 = aie::load_v<PA>(pina); pina += PA;
        aie::accum<acc48, PA> acc2;
        acc2.from_vector(a2, SA);
        aie::vector<TC,PA> c2 = aie::to_vector<TC>(acc2, SC);
        aie::store_v(pout, c2); pout +=PA;
    }  

    for(unsigned i = 0; i < NB/(PB*2); i++)
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        aie::vector<TB, PB> b1 = aie::load_v<PB>(pinb); pinb += PB;
        aie::accum<acc48, PB> acc1;
        acc1.from_vector(b1, SB);
        aie::vector<TC,PB> c1 = aie::to_vector<TC>(acc1, SC);
        aie::store_v(pout, c1); pout +=PB;

        aie::vector<TB, PB> b2 = aie::load_v<PB>(pinb); pinb += PB;
        aie::accum<acc48, PB> acc2;
        acc2.from_vector(b2, SB);
        aie::vector<TC,PB> c2 = aie::to_vector<TC>(acc2, SC);
        aie::store_v(pout, c2); pout +=PB;
    } 
}

/**
 * Concat for AIE.
 * Concatenates two input buffers along the inner dimensions and stores the result in one output buffer.
 * Use this version for a fused SRS operation.
 * @param ina Input buffer containing the first data to be processed.
 * @param inb Input buffer containing the second data to be processed.
 * @param out Output buffer to store the concatenated data.
 * @tparam TA Data type of the elements in the first input buffer.
 * @tparam TB Data type of the elements in the second input buffer.
 * @tparam TC Data type of the elements in the output buffer.
 * @tparam NA Total number of elements in the first input buffer.
 * @tparam NB Total number of elements in the second input buffer.
 * @tparam DA Number times to repeat reading PA elements from the first input buffer per inner dimension.
 * @tparam DB Number times to repeat reading PB elements from the second input buffer per inner dimension.
 * @tparam PA Number of elements to process in parallel in the first input buffer.
 * @tparam PB Number of elements to process in parallel in the second input buffer.
 * @tparam SA Upshift from first buffer into accumulator.
 * @tparam SB Upshift from second buffer into accumulator.
 * @tparam SC Downshift from accumulator into output buffer.
 * @note Parallelism P is limited by memory bandwith of 256bit. P * size(T) <= 256 bit.. Assumes NA and NB are multiples of P*2.
 */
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
                      adf::output_buffer<TC> &__restrict out){
	aie::set_saturation(aie::saturation_mode::saturate);

    TA* __restrict pina = ina.data();
    TB* __restrict pinb = inb.data();

    TC* __restrict pout = out.data();

    for(int i = 0; i < NA/PA/DA + NB/PB/DB; i++) 
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        for(unsigned j = 0; j < DA; j++)
        chess_prepare_for_pipelining
        chess_flatten_loop
        {
            aie::vector<TA, PA/2> a1 = aie::load_v<PA/2>(pina); pina += PA/2;
            aie::accum<acc48, PA/2> acc1;
            acc1.from_vector(a1, SA);
            aie::vector<TC,PA/2> c1 = aie::to_vector<TC>(acc1, SC);
            aie::store_v(pout, c1); pout +=PA/2;

            aie::vector<TA, PA/2> a2 = aie::load_v<PA/2>(pina); pina += PA/2;
            aie::accum<acc48, PA/2> acc2;
            acc2.from_vector(a2, SA);
            aie::vector<TC,PA/2> c2 = aie::to_vector<TC>(acc2, SC);
            aie::store_v(pout, c2); pout +=PA/2;
        }  

        for(unsigned j = 0; j < DB; j++)
        chess_prepare_for_pipelining
        chess_flatten_loop
        {
            aie::vector<TB, PB/2> b1 = aie::load_v<PB/2>(pinb); pinb += PB/2;
            aie::accum<acc48, PB/2> acc1;
            acc1.from_vector(b1, SB);
            aie::vector<TC,PB/2> c1 = aie::to_vector<TC>(acc1, SC);
            aie::store_v(pout, c1); pout +=PB/2;

            aie::vector<TB, PB/2> b2 = aie::load_v<PB/2>(pinb); pinb += PB/2;
            aie::accum<acc48, PB/2> acc2;
            acc2.from_vector(b2, SB);
            aie::vector<TC,PB/2> c2 = aie::to_vector<TC>(acc2, SC);
            aie::store_v(pout, c2); pout +=PB/2;
        } 
    }
}

/**
 * Concat for AIE.
 * Concatenates two input buffers along the inner dimensions and stores the result in one output buffer.
 * Use this version for a fused SRS operation.
 * @param ina Input buffer containing the first data to be processed.
 * @param inb Input buffer containing the second data to be processed.
 * @param inc Input buffer containing the third data to be processed.
 * @param out Output buffer to store the concatenated data.
 * @tparam TA Data type of the elements in the first input buffer.
 * @tparam TB Data type of the elements in the second input buffer.
 * @tparam TC Data type of the elements in the third input buffer.
 * @tparam TD Data type of the elements in the output buffer.
 * @tparam NA Total number of elements in the first input buffer.
 * @tparam NB Total number of elements in the second input buffer.
 * @tparam NC Total number of elements in the third input buffer.
 * @tparam DA Number times to repeat reading PA elements from the first input buffer per inner dimension.
 * @tparam DB Number times to repeat reading PB elements from the second input buffer per inner dimension.
 * @tparam DC Number times to repeat reading PB elements from the second input buffer per inner dimension.
 * @tparam PA Number of elements to process in parallel in the first input buffer.
 * @tparam PB Number of elements to process in parallel in the second input buffer.
 * @tparam PC Number of elements to process in parallel in the second input buffer.
 * @tparam SA Upshift from first buffer into accumulator.
 * @tparam SB Upshift from second buffer into accumulator.
 * @tparam SC Upshift from third buffer into accumulator.
 * @tparam SD Downshift from accumulator into output buffer.
 * @note Parallelism P is limited by memory bandwith of 256bit. P * size(T) <= 256 bit.. Assumes NA and NB are multiples of P*2.
 */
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
                      adf::output_buffer<TD> &__restrict out){
	aie::set_saturation(aie::saturation_mode::saturate);

    TA* __restrict pina = ina.data();
    TB* __restrict pinb = inb.data();
    TC* __restrict pinc = inc.data();

    TD* __restrict pout = out.data();

    for(int i = 0; i < NA/PA/DA + NB/PB/DB + NC/PC/DC; i++) 
    chess_prepare_for_pipelining
    chess_flatten_loop
    {
        for(unsigned j = 0; j < DA; j++)
        chess_prepare_for_pipelining
        chess_flatten_loop
        {
            aie::vector<TA, PA/2> a1 = aie::load_v<PA/2>(pina); pina += PA/2;
            aie::accum<acc48, PA/2> acc1;
            acc1.from_vector(a1, SA);
            aie::vector<TD,PA/2> d1 = aie::to_vector<TD>(acc1, SD);
            aie::store_v(pout, d1); pout +=PA/2;

            aie::vector<TA, PA/2> a2 = aie::load_v<PA/2>(pina); pina += PA/2;
            aie::accum<acc48, PA/2> acc2;
            acc2.from_vector(a2, SA);
            aie::vector<TD,PA/2> d2 = aie::to_vector<TD>(acc2, SD);
            aie::store_v(pout, d2); pout +=PA/2;
        }  

        for(unsigned j = 0; j < DB; j++)
        chess_prepare_for_pipelining
        chess_flatten_loop
        {
            aie::vector<TB, PB/2> b1 = aie::load_v<PB/2>(pinb); pinb += PB/2;
            aie::accum<acc48, PB/2> acc1;
            acc1.from_vector(b1, SB);
            aie::vector<TD,PB/2> d1 = aie::to_vector<TD>(acc1, SD);
            aie::store_v(pout, d1); pout +=PB/2;

            aie::vector<TB, PB/2> b2 = aie::load_v<PB/2>(pinb); pinb += PB/2;
            aie::accum<acc48, PB/2> acc2;
            acc2.from_vector(b2, SB);
            aie::vector<TD,PB/2> d2 = aie::to_vector<TD>(acc2, SD);
            aie::store_v(pout, d2); pout +=PB/2;
        } 

        for(unsigned j = 0; j < DC; j++)
        chess_prepare_for_pipelining
        chess_flatten_loop
        {
            aie::vector<TC, PC/2> c1 = aie::load_v<PC/2>(pinc); pinc += PC/2;
            aie::accum<acc48, PC/2> acc1;
            acc1.from_vector(c1, SC);
            aie::vector<TD,PC/2> d1 = aie::to_vector<TD>(acc1, SD);
            aie::store_v(pout, d1); pout +=PC/2;

            aie::vector<TC, PC/2> c2 = aie::load_v<PC/2>(pinc); pinc += PC/2;
            aie::accum<acc48, PC/2> acc2;
            acc2.from_vector(c2, SC);
            aie::vector<TD,PC/2> d2 = aie::to_vector<TD>(acc2, SD);
            aie::store_v(pout, d2); pout +=PC/2;
        } 
    }
}