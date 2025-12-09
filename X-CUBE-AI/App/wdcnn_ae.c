/**
  ******************************************************************************
  * @file    wdcnn_ae.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2025-12-08T00:49:31+0900
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "wdcnn_ae.h"
#include "wdcnn_ae_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_wdcnn_ae
 
#undef AI_WDCNN_AE_MODEL_SIGNATURE
#define AI_WDCNN_AE_MODEL_SIGNATURE     "0x98e271696f76c8203fd5f3f3f484e7df"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2025-12-08T00:49:31+0900"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_WDCNN_AE_N_BATCHES
#define AI_WDCNN_AE_N_BATCHES         (1)

static ai_ptr g_wdcnn_ae_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_wdcnn_ae_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  tds_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 6, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 512, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  _Reshape_output_0_to_chfirst_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 512, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  x_raw_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 2048, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2048, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1024, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 512, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  _Add_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 512, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  _global_pool_GlobalAveragePool_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 8, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_tds_decoder_tds_2_Relu_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 8, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  recon_tds_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 6, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_0_Resize_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1024, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1024, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_2_Relu_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1024, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_3_Resize_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2048, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2048, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_5_Relu_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2048, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_6_Resize_output_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 4096, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  recon_raw_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 2048, AI_STATIC)

/* Array#20 */
AI_ARRAY_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 3072, AI_STATIC)

/* Array#21 */
AI_ARRAY_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 512, AI_STATIC)

/* Array#22 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 256, AI_STATIC)

/* Array#23 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#24 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 12, AI_STATIC)

/* Array#25 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#26 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 12, AI_STATIC)

/* Array#27 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#28 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 16, AI_STATIC)

/* Array#29 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 8, AI_STATIC)

/* Array#30 */
AI_ARRAY_OBJ_DECLARE(
  recon_tds_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 48, AI_STATIC)

/* Array#31 */
AI_ARRAY_OBJ_DECLARE(
  recon_tds_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#32 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 12, AI_STATIC)

/* Array#33 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#34 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 12, AI_STATIC)

/* Array#35 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 2, AI_STATIC)

/* Array#36 */
AI_ARRAY_OBJ_DECLARE(
  recon_raw_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#37 */
AI_ARRAY_OBJ_DECLARE(
  recon_raw_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#38 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#39 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_scratch1_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 4, AI_STATIC)

/* Array#40 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#41 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_scratch1_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 4, AI_STATIC)

/* Array#42 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#43 */
AI_ARRAY_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_scratch1_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 4, AI_STATIC)

/* Array#44 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#45 */
AI_ARRAY_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/* Array#46 */
AI_ARRAY_OBJ_DECLARE(
  recon_raw_scratch0_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  _Add_output_0_output, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 256), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_Add_output_0_output_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  _Reshape_output_0_to_chfirst_output, AI_STATIC,
  1, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 256), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_Reshape_output_0_to_chfirst_output_array, NULL)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_0_Resize_output_0_output, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 512), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_0_Resize_output_0_output_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_bias, AI_STATIC,
  3, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_1_Conv_output_0_bias_array, NULL)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_output, AI_STATIC,
  4, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 512), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_1_Conv_output_0_output_array, NULL)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_scratch0, AI_STATIC,
  5, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 3), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_1_Conv_output_0_scratch0_array, NULL)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_weights, AI_STATIC,
  6, 0x0,
  AI_SHAPE_INIT(4, 2, 1, 3, 2), AI_STRIDE_INIT(4, 4, 8, 16, 16),
  1, &_decoder_raw_decoder_raw_1_Conv_output_0_weights_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_2_Relu_output_0_output, AI_STATIC,
  7, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 512), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_2_Relu_output_0_output_array, NULL)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_3_Resize_output_0_output, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1024), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_3_Resize_output_0_output_array, NULL)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_bias, AI_STATIC,
  9, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_4_Conv_output_0_bias_array, NULL)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_output, AI_STATIC,
  10, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1024), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_4_Conv_output_0_output_array, NULL)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_scratch0, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 3), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_4_Conv_output_0_scratch0_array, NULL)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_weights, AI_STATIC,
  12, 0x0,
  AI_SHAPE_INIT(4, 2, 1, 3, 2), AI_STRIDE_INIT(4, 4, 8, 16, 16),
  1, &_decoder_raw_decoder_raw_4_Conv_output_0_weights_array, NULL)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_5_Relu_output_0_output, AI_STATIC,
  13, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1024), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_5_Relu_output_0_output_array, NULL)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_raw_decoder_raw_6_Resize_output_0_output, AI_STATIC,
  14, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 2048), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_decoder_raw_decoder_raw_6_Resize_output_0_output_array, NULL)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_bias, AI_STATIC,
  15, 0x0,
  AI_SHAPE_INIT(4, 1, 8, 1, 1), AI_STRIDE_INIT(4, 4, 4, 32, 32),
  1, &_decoder_tds_decoder_tds_1_Gemm_output_0_bias_array, NULL)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_output, AI_STATIC,
  16, 0x0,
  AI_SHAPE_INIT(4, 1, 8, 1, 1), AI_STRIDE_INIT(4, 4, 4, 32, 32),
  1, &_decoder_tds_decoder_tds_1_Gemm_output_0_output_array, NULL)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_weights, AI_STATIC,
  17, 0x0,
  AI_SHAPE_INIT(4, 2, 8, 1, 1), AI_STRIDE_INIT(4, 4, 8, 64, 64),
  1, &_decoder_tds_decoder_tds_1_Gemm_output_0_weights_array, NULL)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  _decoder_tds_decoder_tds_2_Relu_output_0_output, AI_STATIC,
  18, 0x0,
  AI_SHAPE_INIT(4, 1, 8, 1, 1), AI_STRIDE_INIT(4, 4, 4, 32, 32),
  1, &_decoder_tds_decoder_tds_2_Relu_output_0_output_array, NULL)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_bias, AI_STATIC,
  19, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_0_Conv_output_0_bias_array, NULL)

/* Tensor #20 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_output, AI_STATIC,
  20, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1024), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_0_Conv_output_0_output_array, NULL)

/* Tensor #21 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_scratch0, AI_STATIC,
  21, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 128), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &_encoder_encoder_0_Conv_output_0_scratch0_array, NULL)

/* Tensor #22 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_scratch1, AI_STATIC,
  22, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 2), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_0_Conv_output_0_scratch1_array, NULL)

/* Tensor #23 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_weights, AI_STATIC,
  23, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 128, 2), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_0_Conv_output_0_weights_array, NULL)

/* Tensor #24 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_bias, AI_STATIC,
  24, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_3_Conv_output_0_bias_array, NULL)

/* Tensor #25 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_output, AI_STATIC,
  25, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 512), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_3_Conv_output_0_output_array, NULL)

/* Tensor #26 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_scratch0, AI_STATIC,
  26, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 3), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_3_Conv_output_0_scratch0_array, NULL)

/* Tensor #27 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_scratch1, AI_STATIC,
  27, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 2), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_3_Conv_output_0_scratch1_array, NULL)

/* Tensor #28 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_weights, AI_STATIC,
  28, 0x0,
  AI_SHAPE_INIT(4, 2, 1, 3, 2), AI_STRIDE_INIT(4, 4, 8, 16, 16),
  1, &_encoder_encoder_3_Conv_output_0_weights_array, NULL)

/* Tensor #29 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_bias, AI_STATIC,
  29, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_6_Conv_output_0_bias_array, NULL)

/* Tensor #30 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_output, AI_STATIC,
  30, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 256), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_6_Conv_output_0_output_array, NULL)

/* Tensor #31 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_scratch0, AI_STATIC,
  31, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 3), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_6_Conv_output_0_scratch0_array, NULL)

/* Tensor #32 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_scratch1, AI_STATIC,
  32, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 2), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_encoder_encoder_6_Conv_output_0_scratch1_array, NULL)

/* Tensor #33 */
AI_TENSOR_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_weights, AI_STATIC,
  33, 0x0,
  AI_SHAPE_INIT(4, 2, 1, 3, 2), AI_STRIDE_INIT(4, 4, 8, 16, 16),
  1, &_encoder_encoder_6_Conv_output_0_weights_array, NULL)

/* Tensor #34 */
AI_TENSOR_OBJ_DECLARE(
  _global_pool_GlobalAveragePool_output_0_output, AI_STATIC,
  34, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 1), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &_global_pool_GlobalAveragePool_output_0_output_array, NULL)

/* Tensor #35 */
AI_TENSOR_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_bias, AI_STATIC,
  35, 0x0,
  AI_SHAPE_INIT(4, 1, 512, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2048, 2048),
  1, &_tds_to_feature_Gemm_output_0_bias_array, NULL)

/* Tensor #36 */
AI_TENSOR_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_output, AI_STATIC,
  36, 0x0,
  AI_SHAPE_INIT(4, 1, 512, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2048, 2048),
  1, &_tds_to_feature_Gemm_output_0_output_array, NULL)

/* Tensor #37 */
AI_TENSOR_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_output0, AI_STATIC,
  37, 0x0,
  AI_SHAPE_INIT(4, 1, 256, 1, 2), AI_STRIDE_INIT(4, 4, 4, 1024, 1024),
  1, &_tds_to_feature_Gemm_output_0_output_array, NULL)

/* Tensor #38 */
AI_TENSOR_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_weights, AI_STATIC,
  38, 0x0,
  AI_SHAPE_INIT(4, 6, 512, 1, 1), AI_STRIDE_INIT(4, 4, 24, 12288, 12288),
  1, &_tds_to_feature_Gemm_output_0_weights_array, NULL)

/* Tensor #39 */
AI_TENSOR_OBJ_DECLARE(
  recon_raw_bias, AI_STATIC,
  39, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &recon_raw_bias_array, NULL)

/* Tensor #40 */
AI_TENSOR_OBJ_DECLARE(
  recon_raw_output, AI_STATIC,
  40, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 2048), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &recon_raw_output_array, NULL)

/* Tensor #41 */
AI_TENSOR_OBJ_DECLARE(
  recon_raw_scratch0, AI_STATIC,
  41, 0x0,
  AI_SHAPE_INIT(4, 1, 2, 1, 3), AI_STRIDE_INIT(4, 4, 4, 8, 8),
  1, &recon_raw_scratch0_array, NULL)

/* Tensor #42 */
AI_TENSOR_OBJ_DECLARE(
  recon_raw_weights, AI_STATIC,
  42, 0x0,
  AI_SHAPE_INIT(4, 2, 1, 3, 1), AI_STRIDE_INIT(4, 4, 8, 8, 8),
  1, &recon_raw_weights_array, NULL)

/* Tensor #43 */
AI_TENSOR_OBJ_DECLARE(
  recon_tds_bias, AI_STATIC,
  43, 0x0,
  AI_SHAPE_INIT(4, 1, 6, 1, 1), AI_STRIDE_INIT(4, 4, 4, 24, 24),
  1, &recon_tds_bias_array, NULL)

/* Tensor #44 */
AI_TENSOR_OBJ_DECLARE(
  recon_tds_output, AI_STATIC,
  44, 0x0,
  AI_SHAPE_INIT(4, 1, 6, 1, 1), AI_STRIDE_INIT(4, 4, 4, 24, 24),
  1, &recon_tds_output_array, NULL)

/* Tensor #45 */
AI_TENSOR_OBJ_DECLARE(
  recon_tds_weights, AI_STATIC,
  45, 0x0,
  AI_SHAPE_INIT(4, 8, 6, 1, 1), AI_STRIDE_INIT(4, 4, 32, 192, 192),
  1, &recon_tds_weights_array, NULL)

/* Tensor #46 */
AI_TENSOR_OBJ_DECLARE(
  tds_output, AI_STATIC,
  46, 0x0,
  AI_SHAPE_INIT(4, 1, 6, 1, 1), AI_STRIDE_INIT(4, 4, 4, 24, 24),
  1, &tds_output_array, NULL)

/* Tensor #47 */
AI_TENSOR_OBJ_DECLARE(
  x_raw_output, AI_STATIC,
  47, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 2048), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &x_raw_output_array, NULL)



/**  Layer declarations section  **********************************************/


AI_TENSOR_CHAIN_OBJ_DECLARE(
  recon_raw_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_6_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &recon_raw_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &recon_raw_weights, &recon_raw_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &recon_raw_scratch0, NULL)
)

AI_LAYER_OBJ_DECLARE(
  recon_raw_layer, 24,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_if32of32wf32,
  &recon_raw_chain,
  NULL, &recon_raw_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 0, 1, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_float _decoder_raw_decoder_raw_6_Resize_output_0_scales_data[] = { 2.0, 1.0, 1.0, 1.0 };
AI_ARRAY_OBJ_DECLARE(
    _decoder_raw_decoder_raw_6_Resize_output_0_scales, AI_ARRAY_FORMAT_FLOAT,
    _decoder_raw_decoder_raw_6_Resize_output_0_scales_data, _decoder_raw_decoder_raw_6_Resize_output_0_scales_data, 4, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_6_Resize_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_5_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_6_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_6_Resize_output_0_layer, 23,
  UPSAMPLE_TYPE, 0x0, NULL,
  upsample, forward_upsample_nearest,
  &_decoder_raw_decoder_raw_6_Resize_output_0_chain,
  NULL, &recon_raw_layer, AI_STATIC, 
  .scales = &_decoder_raw_decoder_raw_6_Resize_output_0_scales, 
  .center = false, 
  .mode = AI_UPSAMPLE_NEAREST, 
  .nearest_mode = AI_ROUND_FLOOR, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_5_Relu_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_4_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_5_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_5_Relu_output_0_layer, 21,
  NL_TYPE, 0x0, NULL,
  nl, forward_relu,
  &_decoder_raw_decoder_raw_5_Relu_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_6_Resize_output_0_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_3_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_4_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &_decoder_raw_decoder_raw_4_Conv_output_0_weights, &_decoder_raw_decoder_raw_4_Conv_output_0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_decoder_raw_decoder_raw_4_Conv_output_0_scratch0, NULL)
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_4_Conv_output_0_layer, 20,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_if32of32wf32,
  &_decoder_raw_decoder_raw_4_Conv_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_5_Relu_output_0_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 0, 1, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_float _decoder_raw_decoder_raw_3_Resize_output_0_scales_data[] = { 2.0, 1.0, 1.0, 1.0 };
AI_ARRAY_OBJ_DECLARE(
    _decoder_raw_decoder_raw_3_Resize_output_0_scales, AI_ARRAY_FORMAT_FLOAT,
    _decoder_raw_decoder_raw_3_Resize_output_0_scales_data, _decoder_raw_decoder_raw_3_Resize_output_0_scales_data, 4, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_3_Resize_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_2_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_3_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_3_Resize_output_0_layer, 19,
  UPSAMPLE_TYPE, 0x0, NULL,
  upsample, forward_upsample_nearest,
  &_decoder_raw_decoder_raw_3_Resize_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_4_Conv_output_0_layer, AI_STATIC, 
  .scales = &_decoder_raw_decoder_raw_3_Resize_output_0_scales, 
  .center = false, 
  .mode = AI_UPSAMPLE_NEAREST, 
  .nearest_mode = AI_ROUND_FLOOR, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_2_Relu_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_1_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_2_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_2_Relu_output_0_layer, 17,
  NL_TYPE, 0x0, NULL,
  nl, forward_relu,
  &_decoder_raw_decoder_raw_2_Relu_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_3_Resize_output_0_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_0_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_1_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &_decoder_raw_decoder_raw_1_Conv_output_0_weights, &_decoder_raw_decoder_raw_1_Conv_output_0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_decoder_raw_decoder_raw_1_Conv_output_0_scratch0, NULL)
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_1_Conv_output_0_layer, 16,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_if32of32wf32,
  &_decoder_raw_decoder_raw_1_Conv_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_2_Relu_output_0_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 0, 1, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_float _decoder_raw_decoder_raw_0_Resize_output_0_scales_data[] = { 2.0, 1.0, 1.0, 1.0 };
AI_ARRAY_OBJ_DECLARE(
    _decoder_raw_decoder_raw_0_Resize_output_0_scales, AI_ARRAY_FORMAT_FLOAT,
    _decoder_raw_decoder_raw_0_Resize_output_0_scales_data, _decoder_raw_decoder_raw_0_Resize_output_0_scales_data, 4, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_raw_decoder_raw_0_Resize_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_Add_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_raw_decoder_raw_0_Resize_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_raw_decoder_raw_0_Resize_output_0_layer, 15,
  UPSAMPLE_TYPE, 0x0, NULL,
  upsample, forward_upsample_nearest,
  &_decoder_raw_decoder_raw_0_Resize_output_0_chain,
  NULL, &_decoder_raw_decoder_raw_1_Conv_output_0_layer, AI_STATIC, 
  .scales = &_decoder_raw_decoder_raw_0_Resize_output_0_scales, 
  .center = false, 
  .mode = AI_UPSAMPLE_NEAREST, 
  .nearest_mode = AI_ROUND_FLOOR, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  recon_tds_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_tds_decoder_tds_2_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &recon_tds_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &recon_tds_weights, &recon_tds_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  recon_tds_layer, 29,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &recon_tds_chain,
  NULL, &_decoder_raw_decoder_raw_0_Resize_output_0_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_tds_decoder_tds_2_Relu_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_tds_decoder_tds_1_Gemm_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_tds_decoder_tds_2_Relu_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_tds_decoder_tds_2_Relu_output_0_layer, 28,
  NL_TYPE, 0x0, NULL,
  nl, forward_relu,
  &_decoder_tds_decoder_tds_2_Relu_output_0_chain,
  NULL, &recon_tds_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_global_pool_GlobalAveragePool_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_decoder_tds_decoder_tds_1_Gemm_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_decoder_tds_decoder_tds_1_Gemm_output_0_weights, &_decoder_tds_decoder_tds_1_Gemm_output_0_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _decoder_tds_decoder_tds_1_Gemm_output_0_layer, 27,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &_decoder_tds_decoder_tds_1_Gemm_output_0_chain,
  NULL, &_decoder_tds_decoder_tds_2_Relu_output_0_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _global_pool_GlobalAveragePool_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_Add_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_global_pool_GlobalAveragePool_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _global_pool_GlobalAveragePool_output_0_layer, 25,
  POOL_TYPE, 0x0, NULL,
  pool, forward_ap,
  &_global_pool_GlobalAveragePool_output_0_chain,
  NULL, &_decoder_tds_decoder_tds_1_Gemm_output_0_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(1, 256), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 256), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _Add_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_encoder_encoder_6_Conv_output_0_output, &_Reshape_output_0_to_chfirst_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_Add_output_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _Add_output_0_layer, 13,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &_Add_output_0_chain,
  NULL, &_global_pool_GlobalAveragePool_output_0_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_f32, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_encoder_encoder_3_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_encoder_encoder_6_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &_encoder_encoder_6_Conv_output_0_weights, &_encoder_encoder_6_Conv_output_0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_encoder_encoder_6_Conv_output_0_scratch0, &_encoder_encoder_6_Conv_output_0_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  _encoder_encoder_6_Conv_output_0_layer, 9,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool, forward_conv2d_if32of32wf32_nl_pool,
  &_encoder_encoder_6_Conv_output_0_chain,
  NULL, &_Add_output_0_layer, AI_STATIC, 
  .groups = 1, 
  .nl_params = NULL, 
  .nl_func = AI_HANDLE_PTR(forward_lite_nl_relu_if32of32), 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 0, 1, 0), 
  .pool_size = AI_SHAPE_2D_INIT(1, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_f32), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_encoder_encoder_0_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_encoder_encoder_3_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &_encoder_encoder_3_Conv_output_0_weights, &_encoder_encoder_3_Conv_output_0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_encoder_encoder_3_Conv_output_0_scratch0, &_encoder_encoder_3_Conv_output_0_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  _encoder_encoder_3_Conv_output_0_layer, 6,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool, forward_conv2d_if32of32wf32_nl_pool,
  &_encoder_encoder_3_Conv_output_0_chain,
  NULL, &_encoder_encoder_6_Conv_output_0_layer, AI_STATIC, 
  .groups = 1, 
  .nl_params = NULL, 
  .nl_func = AI_HANDLE_PTR(forward_lite_nl_relu_if32of32), 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 0, 1, 0), 
  .pool_size = AI_SHAPE_2D_INIT(1, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_f32), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &x_raw_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_encoder_encoder_0_Conv_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &_encoder_encoder_0_Conv_output_0_weights, &_encoder_encoder_0_Conv_output_0_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_encoder_encoder_0_Conv_output_0_scratch0, &_encoder_encoder_0_Conv_output_0_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  _encoder_encoder_0_Conv_output_0_layer, 3,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool, forward_conv2d_if32of32wf32_nl_pool,
  &_encoder_encoder_0_Conv_output_0_chain,
  NULL, &_encoder_encoder_3_Conv_output_0_layer, AI_STATIC, 
  .groups = 1, 
  .nl_params = NULL, 
  .nl_func = AI_HANDLE_PTR(forward_lite_nl_relu_if32of32), 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 64, 0, 64, 0), 
  .pool_size = AI_SHAPE_2D_INIT(1, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_f32), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _Reshape_output_0_to_chfirst_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_tds_to_feature_Gemm_output_0_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_Reshape_output_0_to_chfirst_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _Reshape_output_0_to_chfirst_layer, 12,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &_Reshape_output_0_to_chfirst_chain,
  NULL, &_encoder_encoder_0_Conv_output_0_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_CHANNEL, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &tds_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &_tds_to_feature_Gemm_output_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &_tds_to_feature_Gemm_output_0_weights, &_tds_to_feature_Gemm_output_0_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  _tds_to_feature_Gemm_output_0_layer, 10,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &_tds_to_feature_Gemm_output_0_chain,
  NULL, &_Reshape_output_0_to_chfirst_layer, AI_STATIC, 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 15932, 1, 1),
    15932, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 24624, 1, 1),
    24624, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WDCNN_AE_IN_NUM, &x_raw_output, &tds_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WDCNN_AE_OUT_NUM, &recon_raw_output, &recon_tds_output),
  &_tds_to_feature_Gemm_output_0_layer, 0xa973a460, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 15932, 1, 1),
      15932, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 24624, 1, 1),
      24624, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WDCNN_AE_IN_NUM, &x_raw_output, &tds_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WDCNN_AE_OUT_NUM, &recon_raw_output, &recon_tds_output),
  &_tds_to_feature_Gemm_output_0_layer, 0xa973a460, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool wdcnn_ae_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_wdcnn_ae_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    x_raw_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6724);
    x_raw_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6724);
    tds_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 14916);
    tds_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 14916);
    _tds_to_feature_Gemm_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 14940);
    _tds_to_feature_Gemm_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 14940);
    _Reshape_output_0_to_chfirst_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 16988);
    _Reshape_output_0_to_chfirst_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 16988);
    _encoder_encoder_0_Conv_output_0_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 14916);
    _encoder_encoder_0_Conv_output_0_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 14916);
    _encoder_encoder_0_Conv_output_0_scratch1_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 15428);
    _encoder_encoder_0_Conv_output_0_scratch1_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 15428);
    _encoder_encoder_0_Conv_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6192);
    _encoder_encoder_0_Conv_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6192);
    _encoder_encoder_3_Conv_output_0_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 14384);
    _encoder_encoder_3_Conv_output_0_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 14384);
    _encoder_encoder_3_Conv_output_0_scratch1_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 14408);
    _encoder_encoder_3_Conv_output_0_scratch1_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 14408);
    _encoder_encoder_3_Conv_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _encoder_encoder_3_Conv_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _encoder_encoder_6_Conv_output_0_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 10264);
    _encoder_encoder_6_Conv_output_0_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 10264);
    _encoder_encoder_6_Conv_output_0_scratch1_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 10288);
    _encoder_encoder_6_Conv_output_0_scratch1_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 10288);
    _encoder_encoder_6_Conv_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 10304);
    _encoder_encoder_6_Conv_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 10304);
    _Add_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _Add_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _global_pool_GlobalAveragePool_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8216);
    _global_pool_GlobalAveragePool_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8216);
    _decoder_tds_decoder_tds_1_Gemm_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8224);
    _decoder_tds_decoder_tds_1_Gemm_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8224);
    _decoder_tds_decoder_tds_2_Relu_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8256);
    _decoder_tds_decoder_tds_2_Relu_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8256);
    recon_tds_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8216);
    recon_tds_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8216);
    _decoder_raw_decoder_raw_0_Resize_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    _decoder_raw_decoder_raw_0_Resize_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    _decoder_raw_decoder_raw_1_Conv_output_0_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _decoder_raw_decoder_raw_1_Conv_output_0_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _decoder_raw_decoder_raw_1_Conv_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 12336);
    _decoder_raw_decoder_raw_1_Conv_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 12336);
    _decoder_raw_decoder_raw_2_Relu_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    _decoder_raw_decoder_raw_2_Relu_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    _decoder_raw_decoder_raw_3_Resize_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 12336);
    _decoder_raw_decoder_raw_3_Resize_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 12336);
    _decoder_raw_decoder_raw_4_Conv_output_0_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _decoder_raw_decoder_raw_4_Conv_output_0_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 6168);
    _decoder_raw_decoder_raw_4_Conv_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 12312);
    _decoder_raw_decoder_raw_4_Conv_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 12312);
    _decoder_raw_decoder_raw_5_Relu_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 24);
    _decoder_raw_decoder_raw_5_Relu_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 24);
    _decoder_raw_decoder_raw_6_Resize_output_0_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    _decoder_raw_decoder_raw_6_Resize_output_0_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8240);
    recon_raw_scratch0_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 8192);
    recon_raw_scratch0_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 8192);
    recon_raw_output_array.data = AI_PTR(g_wdcnn_ae_activations_map[0] + 0);
    recon_raw_output_array.data_start = AI_PTR(g_wdcnn_ae_activations_map[0] + 0);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool wdcnn_ae_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_wdcnn_ae_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    _tds_to_feature_Gemm_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _tds_to_feature_Gemm_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 0);
    _tds_to_feature_Gemm_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 0);
    _tds_to_feature_Gemm_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _tds_to_feature_Gemm_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 12288);
    _tds_to_feature_Gemm_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 12288);
    _encoder_encoder_0_Conv_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_0_Conv_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 14336);
    _encoder_encoder_0_Conv_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 14336);
    _encoder_encoder_0_Conv_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_0_Conv_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15360);
    _encoder_encoder_0_Conv_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15360);
    _encoder_encoder_3_Conv_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_3_Conv_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15368);
    _encoder_encoder_3_Conv_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15368);
    _encoder_encoder_3_Conv_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_3_Conv_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15416);
    _encoder_encoder_3_Conv_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15416);
    _encoder_encoder_6_Conv_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_6_Conv_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15424);
    _encoder_encoder_6_Conv_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15424);
    _encoder_encoder_6_Conv_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _encoder_encoder_6_Conv_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15472);
    _encoder_encoder_6_Conv_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15472);
    _decoder_tds_decoder_tds_1_Gemm_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _decoder_tds_decoder_tds_1_Gemm_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15480);
    _decoder_tds_decoder_tds_1_Gemm_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15480);
    _decoder_tds_decoder_tds_1_Gemm_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _decoder_tds_decoder_tds_1_Gemm_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15544);
    _decoder_tds_decoder_tds_1_Gemm_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15544);
    recon_tds_weights_array.format |= AI_FMT_FLAG_CONST;
    recon_tds_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15576);
    recon_tds_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15576);
    recon_tds_bias_array.format |= AI_FMT_FLAG_CONST;
    recon_tds_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15768);
    recon_tds_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15768);
    _decoder_raw_decoder_raw_1_Conv_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _decoder_raw_decoder_raw_1_Conv_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15792);
    _decoder_raw_decoder_raw_1_Conv_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15792);
    _decoder_raw_decoder_raw_1_Conv_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _decoder_raw_decoder_raw_1_Conv_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15840);
    _decoder_raw_decoder_raw_1_Conv_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15840);
    _decoder_raw_decoder_raw_4_Conv_output_0_weights_array.format |= AI_FMT_FLAG_CONST;
    _decoder_raw_decoder_raw_4_Conv_output_0_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15848);
    _decoder_raw_decoder_raw_4_Conv_output_0_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15848);
    _decoder_raw_decoder_raw_4_Conv_output_0_bias_array.format |= AI_FMT_FLAG_CONST;
    _decoder_raw_decoder_raw_4_Conv_output_0_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15896);
    _decoder_raw_decoder_raw_4_Conv_output_0_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15896);
    recon_raw_weights_array.format |= AI_FMT_FLAG_CONST;
    recon_raw_weights_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15904);
    recon_raw_weights_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15904);
    recon_raw_bias_array.format |= AI_FMT_FLAG_CONST;
    recon_raw_bias_array.data = AI_PTR(g_wdcnn_ae_weights_map[0] + 15928);
    recon_raw_bias_array.data_start = AI_PTR(g_wdcnn_ae_weights_map[0] + 15928);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_wdcnn_ae_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_WDCNN_AE_MODEL_NAME,
      .model_signature   = AI_WDCNN_AE_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 596067,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0xa973a460,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_wdcnn_ae_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_WDCNN_AE_MODEL_NAME,
      .model_signature   = AI_WDCNN_AE_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 596067,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0xa973a460,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_wdcnn_ae_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_wdcnn_ae_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_wdcnn_ae_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_wdcnn_ae_create(network, AI_WDCNN_AE_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_wdcnn_ae_data_params_get(&params) != true) {
    err = ai_wdcnn_ae_get_error(*network);
    return err;
  }
#if defined(AI_WDCNN_AE_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_WDCNN_AE_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_wdcnn_ae_init(*network, &params) != true) {
    err = ai_wdcnn_ae_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_wdcnn_ae_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_wdcnn_ae_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_wdcnn_ae_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_wdcnn_ae_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= wdcnn_ae_configure_weights(net_ctx, params);
  ok &= wdcnn_ae_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_wdcnn_ae_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_wdcnn_ae_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_WDCNN_AE_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

