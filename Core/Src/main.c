/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */

/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "usb_host.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <string.h>
#include <stdio.h>
#include <float.h>
#include <math.h>

#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"
#include "semphr.h"
#include "usbh_audio.h"
#include "i2c.h"
#include "i2c_lcd.h"

#include "ai_datatypes_defines.h"
#include "ai_platform.h"
#include "wdcnn_ae.h"
#include "wdcnn_ae_data.h"
#include "app_x-cube-ai.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */
// 진동 데이터 센싱 관련 상수 정의
#define SAMPLES_TO_SAVE 2048
#define CHANNELS 2
#define BYTES_PER_SAMPLE 3
#define FRAME_SIZE (CHANNELS * BYTES_PER_SAMPLE)
#define SCALE_FACTOR (0.10197f / (32550.0f * 1.02575f))
#define DOWNSAMPLE_FACTOR 3
#define NUM_CLASSES 2   // 0: Normal(정상), 1: Fault(비정상)
#define CPU_CLOCK_HZ SystemCoreClock

#define AE_OUT_DIM   (AI_WDCNN_AE_OUT_1_SIZE)
// 라벨은 그대로 쓰고, cls=0/1만 구분
static const char* kLabels[2] = { "Normal", "Abnormal" };
#define AE_THRESHOLD   1.795752e+00f //1.019033e+00



#define RAW_MEAN   (2.114022383e-03f)  // 예:  1.234567e-03f
#define RAW_STD    (2.735207677e-01f)  // 예:  5.678901e-02f
static const float TDS_MEAN[6] = {
		2.732716501e-01f, 1.175555468e+00f, 2.563099146e+00f, 2.981412649e+00f, 6.232337952e-01f, 2.184617043e+00f   // Python 값으로 교체
};
static const float TDS_STD[6] = {
		1.185266767e-02, 9.522953629e-02, 2.195871472e-01, 2.879778147e-01, 1.521969140e-01, 2.726740539e-01
};
#define LAMBDA_TDS_SCORE   1.0f

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
extern CRC_HandleTypeDef hcrc;
extern I2C_HandleTypeDef hi2c1;
extern UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
/* 전역/외부 심볼 */
extern CRC_HandleTypeDef hcrc;
extern ApplicationTypeDef Appli_state;
extern char USBHPath[4];
extern USBH_HandleTypeDef hUsbHostFS;
// 데이터 수집 완료를 알리기 위한 바이너리 세마포어 핸들
SemaphoreHandle_t xDataReadySemaphore;
// USBReadTask에서 수집하고 modelTask에서 사용할 공유 데이터 버퍼
static float sample_buffer[SAMPLES_TO_SAVE];
extern UART_HandleTypeDef huart2;

static ai_u8    activations[AI_WDCNN_AE_DATA_ACTIVATIONS_SIZE];

// 입력: raw_z (길이 2048), tds_z (길이 6)
static ai_float in_raw_z[AI_WDCNN_AE_IN_1_SIZE];   // 2048일 것
static ai_float in_tds_z[6];

// 출력: recon_raw_z, recon_tds_z
static ai_float out_raw_z[AI_WDCNN_AE_OUT_1_SIZE];
static ai_float out_tds_z[6];  // 실제 매크로가 있다면 그걸 사용

#define NUM_MEASUREMENTS 100

//static float initial_g_usb_times[NUM_MEASUREMENTS];
static float g_usb_times[NUM_MEASUREMENTS];
static float g_model_times[NUM_MEASUREMENTS];
static float g_lcd_times[NUM_MEASUREMENTS];
static int   g_meas_count = 0;

/* ai_input / ai_output 전역 포인터는 더 이상 사용 안 하므로 제거 */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART2_UART_Init(void);
static void MX_I2C1_Init(void);
static void MX_CRC_Init(void);
void MX_USB_HOST_Process(void);

/* USER CODE BEGIN PFP */
/* Cube가 I2C를 생성했다면 i2c.h가 생기며 MX_I2C1_Init도 생성됩니다.
   나중에 LCD를 쓸 때 main에서 MX_I2C1_Init()을 호출할 계획이면
   i2c.h를 include하고 아래 프로토타입을 추가하세요. (지금은 호출하지 않음)
   // #include "i2c.h"
   // static void MX_I2C1_Init(void);
*/
int32_t convert24bitToInt32(uint8_t *p);

/* 프린트/태스크/헬퍼 함수 프로토타입 */
//void vUSBhostTask(void *pv);
void vPrintString(const char *str);
void vUSBReadTask(void *pvParameters);
void DumpHexUART(uint8_t *buf, uint16_t len);
void modelTask(void *pvParameters);
void vLCDTask(void *pvParameters);
void vUSBhostTask(void *pvParameters);

static void USB_Recover(void);
static const char* HostStateStr(ApplicationTypeDef s);
static bool USB_WaitReady(uint32_t wait_ms);

static bool USB_ReadBlock(float *MAI, int N, float *);
static bool Model_Init(void);
static bool Model_RunOnce(const float *in2048, int *top_cls, float *top_prob);
static void LCD_PrintPaddedLine(uint8_t row, const char* s);
static void LCD_ShowResult(int cls, float prob);
static void compute_tds_features(const float *x, int N, float tds_out[6]);

static void DWT_Init(void);
static void PrintTimeStats(const char* name, const float* arr, int n);

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
/* USER 영역(전역 함수 구현 전 준비 공간) */
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */
  /* (필요 시 프리런 초기화 코드) */
  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */
  /* 현재 구성 유지: HSI → PLL → SYSCLK=84MHz, PLLQ=7로 48MHz 확보 */
  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART2_UART_Init();
  MX_USB_HOST_Init();
  MX_I2C1_Init();
  MX_CRC_Init();
  /* USER CODE BEGIN 2 */
  const char *boot = "[BOOT] UART ready\r\n";
  HAL_UART_Transmit(&huart2, (uint8_t*)boot, strlen(boot), 100);

  xDataReadySemaphore = xSemaphoreCreateBinary();
  if (xDataReadySemaphore == NULL) {
      vPrintString("[ERROR] Failed to create data ready semaphore!\r\n");
      while(1); // 시스템 정지
  }

//  xTaskCreate(vUSBhostTask, "USB host", 512, NULL, 4, NULL);
//  xTaskCreate(vUSBReadTask, "USBRead",  1024,  NULL, 3, NULL);
//  xTaskCreate(vUSBhostTask, "USB host process",  512,  NULL, 4, NULL);
//  xTaskCreate(vLCDTask, "LCD Task", 512, NULL, 1, NULL);
//  xTaskCreate(modelTask, "model Task", 1024*2, NULL, 2, NULL);

  // HAL_Delay 등 기능은 무조건 RTOS 시작 후 실행되게 하기 위해 초기화 늦게 수행
  MX_USB_HOST_Init();
  lcd_init();


  /* [ADD] 모델 초기화 */
  if (!Model_Init()) {
      vPrintString("[AI] init failed\r\n");
      Error_Handler();
  }
  /* USER CODE END 2 */

  DWT_Init();
  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
      uint32_t t0, t1;
      float usb_collect_ms = 0.0f;
//      float usb_ms = 0.0f;
      float model_ms = 0.0f;
      float lcd_ms = 0.0f;


      /* 0) 호스트 상태 갱신 (안전하게 한 번 호출) */
      MX_USB_HOST_Process();

      /* 1) USB_ReadBlock 시간 측정 */
//      t0 = DWT->CYCCNT;
      if (!USB_ReadBlock(sample_buffer, SAMPLES_TO_SAVE, &usb_collect_ms)) {
//          t1 = DWT->CYCCNT;

          vPrintString("[USB] read fail, try recover\r\n");
          // 실패한 경우는 통계에 넣지 않고 그냥 다음 루프로
          continue;
      }
//      t1 = DWT->CYCCNT;
//      usb_ms = (float)(t1 - t0) * 1000.0f / (float)CPU_CLOCK_HZ;

      /* 2) 모델 추론 시간 측정 */
      int   cls  = -1;
      float score = 0.0f;

      t0 = DWT->CYCCNT;
      if (!Model_RunOnce(sample_buffer, &cls, &score)) {
          t1 = DWT->CYCCNT;
          model_ms = (float)(t1 - t0) * 1000.0f / (float)CPU_CLOCK_HZ;

          vPrintString("[AI] inference failed\r\n");
          // 이것도 실패 시 통계에 넣지 않고 다음 루프로
          continue;
      }
      t1 = DWT->CYCCNT;
      model_ms = (float)(t1 - t0) * 1000.0f / (float)CPU_CLOCK_HZ;

      /* 3) LCD 출력 시간 측정 */
      t0 = DWT->CYCCNT;
      LCD_ShowResult(cls, score);
      t1 = DWT->CYCCNT;
      lcd_ms = (float)(t1 - t0) * 1000.0f / (float)CPU_CLOCK_HZ;

      /* 4) 측정값 배열에 저장 */
      if (g_meas_count < NUM_MEASUREMENTS) {
//    	  initial_g_usb_times[g_meas_count]   = usb_ms;
          g_usb_times[g_meas_count]   = usb_collect_ms;
          g_model_times[g_meas_count] = model_ms;
          g_lcd_times[g_meas_count]   = lcd_ms;
          g_meas_count++;
      }

      /* 5) 100번 쌓이면 통계 출력 후 다시 0부터 시작 */
      if (g_meas_count >= NUM_MEASUREMENTS) {
          vPrintString("\r\n====== PIPELINE TIME STATS (ms) ======\r\n");
//          PrintTimeStats("[Initial USB ]",  initial_g_usb_times,   NUM_MEASUREMENTS);
          PrintTimeStats("[USB ]",  g_usb_times,   NUM_MEASUREMENTS);
          PrintTimeStats("[MODEL]", g_model_times, NUM_MEASUREMENTS);
          PrintTimeStats("[LCD ]",  g_lcd_times,   NUM_MEASUREMENTS);
          vPrintString("======================================\r\n");

          g_meas_count = 0;  // 다시 새로 측정 시작
      }

      // 필요하면 전체 루프 주기 조절
      // HAL_Delay(10);  // 예: 루프 사이 10ms 휴식
  }
}


///**
//  * @brief System Clock Configuration
//  * @retval None
//  */
//void SystemClock_Config(void)
//{
//  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
//  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};
//
//  /** Configure the main internal regulator output voltage
//  */
//  __HAL_RCC_PWR_CLK_ENABLE();
//  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE2);
//
//  /** Initializes the RCC Oscillators according to the specified parameters
//  * in the RCC_OscInitTypeDef structure.
//  */
//  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
//  RCC_OscInitStruct.HSEState = RCC_HSE_BYPASS;
//  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
//  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
//  RCC_OscInitStruct.PLL.PLLM = 4;
//  RCC_OscInitStruct.PLL.PLLN = 168;
//  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
//  RCC_OscInitStruct.PLL.PLLQ = 7;
//  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
//  {
//    Error_Handler();
//  }
//
//  /** Initializes the CPU, AHB and APB buses clocks
//  */
//  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
//                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
//  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
//  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
//  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
//  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;
//
//  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
//  {
//    Error_Handler();
//  }
//}

/**
  * @brief CRC Initialization Function
  * @param None
  * @retval None
  */
static void MX_CRC_Init(void)
{

  /* USER CODE BEGIN CRC_Init 0 */

  /* USER CODE END CRC_Init 0 */

  /* USER CODE BEGIN CRC_Init 1 */

  /* USER CODE END CRC_Init 1 */
  hcrc.Instance = CRC;
  if (HAL_CRC_Init(&hcrc) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN CRC_Init 2 */

  /* USER CODE END CRC_Init 2 */

}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.ClockSpeed = 400000;
  hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_2;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{

  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 115200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */

  /* USER CODE END USART2_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin : B1_Pin */
  GPIO_InitStruct.Pin = B1_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_IT_FALLING;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  HAL_GPIO_Init(B1_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pin : LD2_Pin */
  GPIO_InitStruct.Pin = LD2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(LD2_GPIO_Port, &GPIO_InitStruct);

  /* EXTI interrupt init*/
  HAL_NVIC_SetPriority(EXTI15_10_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(EXTI15_10_IRQn);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
/**
  * @brief System Clock Configuration
  * @retval None
  */

/* ====== [ADD] 라벨/유틸 ====== */
static int argmaxf(const ai_float *x, int n) {
    int mi = 0; ai_float mv = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mv) { mv = x[i]; mi = i; }
    return mi;
}
static float softmax_top1_prob(const ai_float *x, int n, int topi) {
    float m = x[0]; for (int i = 1; i < n; ++i) if (x[i] > m) m = x[i];
    double sum = 0.0; for (int i = 0; i < n; ++i) sum += exp((double)(x[i] - m));
    return (float)(exp((double)(x[topi] - m)) / sum);
}

/* ====== [ADD] (선택) DWT 초기화 ====== */
static void DWT_Init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= 1;
}

/* USER CODE BEGIN 4 */

static void PrintTimeStats(const char* name, const float* arr, int n)
{
    float min_v = FLT_MAX;
    float max_v = 0.0f;
    double sum = 0.0;

    for (int i = 0; i < n; ++i) {
        float v = arr[i];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum += (double)v;
    }

    double avg = sum / (double)n;

    double sum_sq_diff = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)arr[i] - avg;
        sum_sq_diff += diff * diff;
    }
    double var = sum_sq_diff / (double)n;
    double std = sqrt(var);

    char buf[128];
    int len = 0;

    len = snprintf(buf, sizeof(buf),
                   "%s: avg=%.3f ms, std=%.3f ms, min=%.3f ms, max=%.3f ms\r\n",
                   name, (float)avg, (float)std, min_v, max_v);
    HAL_UART_Transmit(&huart2, (uint8_t*)buf, len, HAL_MAX_DELAY);
}


static const char* HostStateStr(ApplicationTypeDef s){
    switch(s){
      case APPLICATION_IDLE: return "IDLE";
      case APPLICATION_START: return "START";
      case APPLICATION_READY: return "READY";
      case APPLICATION_DISCONNECT: return "DISCONN";
      default: return "?";
    }
}

// x: 길이 N의 float 배열 (raw 신호)
// tds_out[6] = [RMS, P2P, Crest, Impulse, Skewness, Kurtosis]
static void compute_tds_features(const float *x, int N, float tds_out[6])
{
    double sum = 0.0;
    double sum_sq = 0.0;
    double max_v = -1e30, min_v = 1e30;
    double sum_abs = 0.0;

    for (int i = 0; i < N; ++i) {
        double v = (double)x[i];
        sum     += v;
        sum_sq  += v * v;
        sum_abs += fabs(v);
        if (v > max_v) max_v = v;
        if (v < min_v) min_v = v;
    }

    double mean = sum / (double)N;
    double var  = sum_sq / (double)N - mean * mean;
    if (var < 1e-24) var = 1e-24;
    double std  = sqrt(var);

    // RMS
    double rms = sqrt(sum_sq / (double)N);

    // peak-to-peak
    double p2p = max_v - min_v;

    // 절댓값 평균
    double mean_abs = sum_abs / (double)N;
    if (mean_abs < 1e-24) mean_abs = 1e-24;

    // Crest factor = max(|x|) / RMS
    double max_abs = fabs(max_v);
    double min_abs = fabs(min_v);
    if (min_abs > max_abs) max_abs = min_abs;
    if (rms < 1e-24) rms = 1e-24;
    double crest = max_abs / rms;

    // Impulse factor = max(|x|) / mean(|x|)
    double impulse = max_abs / mean_abs;

    // Skewness, Kurtosis
    double sum_skew = 0.0;
    double sum_kurt = 0.0;
    for (int i = 0; i < N; ++i) {
        double z = ( (double)x[i] - mean ) / std;
        double z2 = z * z;
        sum_skew += z * z2;      // z^3
        sum_kurt += z2 * z2;     // z^4
    }
    double skew = sum_skew / (double)N;
    double kurt = sum_kurt / (double)N;

    tds_out[0] = (float)rms;
    tds_out[1] = (float)p2p;
    tds_out[2] = (float)crest;
    tds_out[3] = (float)impulse;
    tds_out[4] = (float)skew;
    tds_out[5] = (float)kurt;
}


// 상단에 선언
static void USB_Recover(void) {
    vPrintString("[USB] recover: re-init host\r\n");
    USBH_Stop(&hUsbHostFS);
    USBH_DeInit(&hUsbHostFS);
    MX_USB_HOST_Init();
}

static bool USB_WaitReady(uint32_t wait_ms)
{
    uint32_t t0 = HAL_GetTick();
    ApplicationTypeDef last = Appli_state;

    while ((HAL_GetTick() - t0) < wait_ms) {
        MX_USB_HOST_Process();
        if (Appli_state != last) {
            char msg[48];
            snprintf(msg, sizeof(msg), "[USB] host=%s\r\n", HostStateStr(Appli_state));
            vPrintString(msg);
            last = Appli_state;
        }
        if (Appli_state == APPLICATION_READY)
            return true;
        HAL_Delay(2); // 여유 있게
    }
    return false;
}

static bool USB_ReadBlock(float *dst, int N, float *collect_ms)
{
    static uint8_t isoc_submitted = 0;
    uint32_t t0_cycles = 0, t1_cycles = 0;
    bool timing_started = false;

    if (Appli_state != APPLICATION_READY) {
        if (!USB_WaitReady(20000)) {
            vPrintString("[USB] not READY (timeout)\r\n");
            return false;
        }
        isoc_submitted = 0;
    }

    AUDIO_HandleTypeDef *audio_handle =
        (AUDIO_HandleTypeDef *)((hUsbHostFS.pActiveClass) ? hUsbHostFS.pActiveClass->pData : NULL);
    if (!(audio_handle && audio_handle->microphone.supported)) {
        vPrintString("[USB] audio class not ready\r\n");
        return false;
    }

    const uint32_t FRAME_TIMEOUT_MS = 2000;
    uint32_t last_frame_tick = HAL_GetTick();
    int collected = 0;

    while (collected < N) {
        MX_USB_HOST_Process();

        if (Appli_state == APPLICATION_DISCONNECT || hUsbHostFS.pActiveClass == NULL) {
            vPrintString("[USB] disconnected during read\r\n");
            return false;
        }

        uint8_t *ubuf = audio_handle->microphone.buf;

        if (!isoc_submitted) {
            if (USBH_IsocReceiveData(&hUsbHostFS, ubuf,
                    audio_handle->microphone.frame_length,
                    audio_handle->microphone.Pipe) == USBH_OK) {
                isoc_submitted = 1;
                last_frame_tick = HAL_GetTick();
            }
            if ((HAL_GetTick() - last_frame_tick) > FRAME_TIMEOUT_MS)
                return false;
            HAL_Delay(2);
            continue;
        }

        USBH_URBStateTypeDef urb =
            USBH_LL_GetURBState(&hUsbHostFS, audio_handle->microphone.Pipe);

        if (urb == USBH_URB_DONE) {
            int frames_in_buf = audio_handle->microphone.frame_length / FRAME_SIZE;
            for (int i = 0; i < frames_in_buf; i += DOWNSAMPLE_FACTOR) {
                if (collected >= N) break;

                // ★ 첫 샘플 넣는 순간 t0 잡기
                if (!timing_started && collected == 0) {
                    t0_cycles = DWT->CYCCNT;
                    timing_started = true;
                }

                int32_t sv = convert24bitToInt32(&ubuf[i * FRAME_SIZE]);
                float scaled = (float)sv * SCALE_FACTOR;
                dst[collected++] = scaled;

                // ★ 마지막 샘플 채운 순간 t1 잡기
                if (collected >= N && timing_started) {
                    t1_cycles = DWT->CYCCNT;

                    if (collect_ms) {
                        uint32_t diff = t1_cycles - t0_cycles;
                        *collect_ms = (float)diff * 1000.0f / (float)CPU_CLOCK_HZ;
                    }
                    break;
                }
            }
            (void)USBH_IsocReceiveData(&hUsbHostFS, ubuf,
                    audio_handle->microphone.frame_length,
                    audio_handle->microphone.Pipe);
            last_frame_tick = HAL_GetTick();
        }
        else if (urb == USBH_URB_ERROR || urb == USBH_URB_STALL || urb == USBH_URB_NOTREADY) {
            (void)USBH_IsocReceiveData(&hUsbHostFS, ubuf,
                    audio_handle->microphone.frame_length,
                    audio_handle->microphone.Pipe);
        }

        if ((HAL_GetTick() - last_frame_tick) > FRAME_TIMEOUT_MS) {
            vPrintString("[USB] frame timeout\r\n");
            return false;
        }
    }
    return true;
}



/* ====== [ADD] 모델 컨텍스트/초기화/1회 추론 ====== */
typedef struct {
    ai_handle         net;
    ai_network_report report;
    bool              ready;
} model_ctx_t;

static model_ctx_t g_model = {0};

static bool Model_Init(void)
{
    if (g_model.ready) return true;

    const ai_handle acts[] = { activations };

    ai_error err = ai_wdcnn_ae_create_and_init(&g_model.net, acts, NULL);
    if (err.type != AI_ERROR_NONE) {
        vPrintString("[AI] create/init fail\r\n");
        return false;
    }

    if (!ai_wdcnn_ae_get_report(g_model.net, &g_model.report)) {
        vPrintString("[AI] get_report fail\r\n");
        return false;
    }

    /* === 여기 부분을 수정 === */

    /* 원래 코드 (분류기 전용 체크)
    if (g_model.report.n_outputs < 1 ||
        g_model.report.outputs[0].size != NUM_CLASSES) {
        vPrintString("[AI] ERROR: out size mismatch\r\n");
        return false;
    }
    */

    /* 오토인코더 구조에 맞게 “정상적으로 리포트만 왔는지” 정도만 확인 */
    if (g_model.report.n_outputs < 1) {
        vPrintString("[AI] ERROR: no outputs\r\n");
        return false;
    }

    // 디버깅용으로 실제 입/출력 크기를 한 번 찍어 보면 도움이 됩니다.
    {
        char msg[96];
        snprintf(msg, sizeof(msg),
                 "[AI] in_size=%lu, out_size=%lu\r\n",
                 (unsigned long)g_model.report.inputs[0].size,
                 (unsigned long)g_model.report.outputs[0].size);
        vPrintString(msg);
    }

    g_model.ready = true;
    return true;
}



static bool Model_RunOnce(const float *in2048, int *out_cls, float *out_score)
{
    if (!g_model.ready) {
        if (!Model_Init()) {
            vPrintString("[AI] init fail\r\n");
            return false;
        }
    }

    const int N = SAMPLES_TO_SAVE;  // 2048

    // -------------------------------------------------
    // 1) raw 신호에서 TDS 계산 (정규화 전)
    // -------------------------------------------------
    float tds_raw[6];
    compute_tds_features(in2048, N, tds_raw);

    // -------------------------------------------------
    // 2) raw z-score 정규화
    //    z_raw[i] = (x[i] - RAW_MEAN) / RAW_STD
    // -------------------------------------------------
    for (int i = 0; i < N; ++i) {
        float z = (in2048[i] - RAW_MEAN) / RAW_STD;
        in_raw_z[i] = z;
    }

    // -------------------------------------------------
    // 3) TDS z-score 정규화
    //    z_tds[k] = (tds_raw[k] - TDS_MEAN[k]) / TDS_STD[k]
    // -------------------------------------------------
    for (int k = 0; k < 6; ++k) {
        float z = (tds_raw[k] - TDS_MEAN[k]) / TDS_STD[k];
        in_tds_z[k] = z;
    }

    // -------------------------------------------------
    // 4) AI 입력/출력 버퍼 바인딩
    //    - g_model.report.inputs/outputs 템플릿을 복사 후
    //      data 포인터만 우리 버퍼로 교체
    // -------------------------------------------------
    ai_buffer ai_input[AI_WDCNN_AE_IN_NUM];
    ai_buffer ai_output[AI_WDCNN_AE_OUT_NUM];

    /* report에 들어 있는 기본 ai_buffer 템플릿 복사 */
    memcpy(ai_input,  g_model.report.inputs,  sizeof(ai_input));
    memcpy(ai_output, g_model.report.outputs, sizeof(ai_output));

    /* input[0] : raw_z, input[1] : tds_z */
    ai_input[0].data = AI_HANDLE_PTR(in_raw_z);
    if (AI_WDCNN_AE_IN_NUM > 1) {
        ai_input[1].data = AI_HANDLE_PTR(in_tds_z);
    }

    /* output[0] : recon_raw_z, output[1] : recon_tds_z */
    ai_output[0].data = AI_HANDLE_PTR(out_raw_z);
    if (AI_WDCNN_AE_OUT_NUM > 1) {
        ai_output[1].data = AI_HANDLE_PTR(out_tds_z);
    }


    // -------------------------------------------------
    // 5) 추론 실행
    // -------------------------------------------------
    ai_i32 nb = ai_wdcnn_ae_run(g_model.net, ai_input, ai_output);
    if (nb != 1) {
        ai_error e = ai_wdcnn_ae_get_error(g_model.net);
        char msg[96];
        snprintf(msg, sizeof(msg),
                 "[AI] run err type=%d code=%d\r\n",
                 (int)e.type, (int)e.code);
        vPrintString(msg);
        return false;
    }

    // -------------------------------------------------
    // 6) raw_mse, tds_mse 계산 (모두 z-score 공간에서)
    // -------------------------------------------------
    double err_raw = 0.0;
    for (int i = 0; i < N; ++i) {
        float diff = in_raw_z[i] - out_raw_z[i];
        err_raw += (double)diff * (double)diff;
    }
    float raw_mse = (float)(err_raw / (double)N);

    float tds_mse = 0.0f;
    if (AI_WDCNN_AE_OUT_NUM > 1) {
        double err_tds = 0.0;
        for (int k = 0; k < 6; ++k) {
            float diff = in_tds_z[k] - out_tds_z[k];
            err_tds += (double)diff * (double)diff;
        }
        tds_mse = (float)(err_tds / 6.0);
    }

    // Python과 동일한 anomaly score 정의
    float score = raw_mse + LAMBDA_TDS_SCORE * tds_mse;

    // -------------------------------------------------
    // 7) threshold로 Normal / Abnormal 판정
    // -------------------------------------------------
    int cls = (score > AE_THRESHOLD) ? 1 : 0;   // 1: Abnormal, 0: Normal

//    // 디버깅용: score/threshold 로그
//    {
//        char msg[128];
//        snprintf(msg, sizeof(msg),
//                 "[AI] raw_mse=%.3e, tds_mse=%.3e, score=%.3e, thr=%.3e, cls=%d\r\n",
//                 (double)raw_mse, (double)tds_mse,
//                 (double)score, (double)AE_THRESHOLD, cls);
//        vPrintString(msg);
//    }

    if (out_cls)   *out_cls   = cls;
    if (out_score) *out_score = score;

    return true;
}



/* 16x2 LCD 한 줄을 정확히 16자로 출력(남는 칸은 공백 채움) */
static void LCD_PrintPaddedLine(uint8_t row, const char* s) {
    char buf[17];
    /* 좌측 정렬로 16자 채우기, 초과 시 잘라냄 */
    snprintf(buf, sizeof(buf), "%-16.16s", s ? s : "");
    lcd_put_cursor(row, 0);
    lcd_send_string(buf);
}


static void LCD_ShowResult(int cls, float mse_unused)
{
    /* LCD 전체 한 번 클리어 */
    lcd_clear();

    /* 커서를 첫 번째 줄, 0번 칸으로 이동 */
    lcd_put_cursor(0, 0);

    if (cls == 0) {
        /* 정상 */
        lcd_send_string("Normal");
    } else {
        /* 비정상 */
        lcd_send_string("Abnormal");
    }

    /* 두 번째 줄은 그냥 공백으로 초기화 (원하면 다른 문구 넣어도 됨) */
    lcd_put_cursor(1, 0);
    lcd_send_string("                ");  // 16칸 공백
}





void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE2);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 16;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
  RCC_OscInitStruct.PLL.PLLQ = 7;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }

}

/* ===== 사용자 함수 구현부 ===== */
void vApplicationStackOverflowHook(TaskHandle_t xTask, char *pcTaskName)
{
  (void)xTask; (void)pcTaskName;
  taskDISABLE_INTERRUPTS();
  for(;;) { }
}

void vPrintString(const char *str) {
  HAL_UART_Transmit(&huart2, (uint8_t*)str, strlen(str), HAL_MAX_DELAY);
}


/**
  * @brief  받은 진동 데이터 터미널에 출력하는 함수 (디버깅용)
  */
void DumpHexUART(uint8_t *buf, uint16_t len)
{
    char str[80];
    for (uint16_t i = 0; i < len; i += 16)
    {
        int chunk_len = (len - i > 16) ? 16 : (len - i);
        int offset = sprintf(str, "%04X: ", i);
        for (int j = 0; j < chunk_len; j++)
        {
            offset += sprintf(&str[offset], "%02X ", buf[i + j]);
        }
        sprintf(&str[offset], "\r\n");
    }
}

//void vUSBhostTask(void *pvParameters)
//{
//	for (;;) {
//		MX_USB_HOST_Process();
//		vTaskDelay(pdMS_TO_TICKS(1));
//	}
//
//}

//void vUSBhostTask(void *pv) {
////  TickType_t t = xTaskGetTickCount();
//  for (;;) {
//    MX_USB_HOST_Process();
//    vTaskDelayUntil(&t, pdMS_TO_TICKS(1));   // 1ms 권장 (혹은 2~5ms)
//  }
//}


//**
//  * @brief  USB 가속도계로부터 데이터를 읽고 출력하는 태스크. 주기 10ms
//  */
//void vUSBReadTask(void *pvParameters)
//{
////    xLastWakeTime = xTaskGetTickCount();
//    AUDIO_HandleTypeDef *audio_handle;
//    uint8_t *buf;
//
//    int collected_samples = 0;
//    static uint8_t isoc_submitted = 0;
//
////	#define NUM_MEASUREMENTS 100
////    float execution_times[NUM_MEASUREMENTS];
////	static int measurement_count = 0;
////	static uint32_t start_time = 0;
//
//    for (;;) {
//        MX_USB_HOST_Process();
//        audio_handle = (AUDIO_HandleTypeDef *)hUsbHostFS.pActiveClass->pData;
//
//        if (!(audio_handle && audio_handle->microphone.supported)) {
//        	vTaskDelay(pdMS_TO_TICKS(1));
//        	continue;
//        }
//
//        buf = audio_handle->microphone.buf;
//
//        if (!isoc_submitted) {
//            if (USBH_IsocReceiveData(&hUsbHostFS,
//                           buf,
//                           audio_handle->microphone.frame_length,
//                           audio_handle->microphone.Pipe) == USBH_OK) {
//               isoc_submitted = 1;
//            }
//            vTaskDelay(pdMS_TO_TICKS(1));
//            continue;
//        }
//
//        USBH_URBStateTypeDef urb =
//                    USBH_LL_GetURBState(&hUsbHostFS, audio_handle->microphone.Pipe);
//
//        if (urb == USBH_URB_DONE) {
//            int frames_in_buf = audio_handle->microphone.frame_length / FRAME_SIZE;
//
//            for (int i = 0; i < frames_in_buf; i += DOWNSAMPLE_FACTOR){
//               if (collected_samples < SAMPLES_TO_SAVE) {
////                   if (collected_samples == 0) {
////                	   start_time = DWT->CYCCNT;
////                   }
//                    int32_t sample_val = convert24bitToInt32(&buf[i * FRAME_SIZE]);
//                    float scaled_val = (float)sample_val * SCALE_FACTOR;
//                    sample_buffer[collected_samples++] = scaled_val;
//               }
//               // 2048개 샘플이 모두 모였을 때
//               if (collected_samples >= SAMPLES_TO_SAVE){
////                   char buf[128];
////                   // 처음 3개
////                   snprintf(buf, sizeof(buf), "  Start: %.4f, %.4f, %.4f\r\n", sample_buffer[0], sample_buffer[1], sample_buffer[2]);
////                   vPrintString(buf);
////                   if (measurement_count < NUM_MEASUREMENTS) {
////                	   uint32_t end_time = DWT->CYCCNT;
////                	   uint32_t cycles = end_time - start_time;
////						execution_times[measurement_count] = (float)cycles * 1000.0f / (float)CPU_CLOCK_HZ;
////						measurement_count++;
////                   }
//                  collected_samples = 0;
//                  break;
//               }
//            }
//            // 다음 데이터 패킷을 받기 위해 수신 요청을 다시 제출
//            (void)USBH_IsocReceiveData(&hUsbHostFS,
//                                       buf,
//                                       audio_handle->microphone.frame_length,
//                                       audio_handle->microphone.Pipe);
//        	}
//        else{
////        	vTaskDelay(pdMS_TO_TICKS(1));
//        }
////		if (measurement_count >= NUM_MEASUREMENTS) {
////			char tx_buffer[128];
////			int len = 0;
////
////			// 통계 계산
////			float min_time_ticks = FLT_MAX;
////			float max_time_ticks = 0.0f;
////			float sum_time_ticks = 0.0f;
////
////			for (int i = 0; i < NUM_MEASUREMENTS; i++) {
////				float current_time = execution_times[i];
////				sum_time_ticks += current_time;
////				if (current_time < min_time_ticks) min_time_ticks = current_time;
////				if (current_time > max_time_ticks) max_time_ticks = current_time;
////			}
////
////			double avg_time_ticks = (double)sum_time_ticks / NUM_MEASUREMENTS;
////			double sum_of_squared_diffs = 0.0;
////			for (int i = 0; i < NUM_MEASUREMENTS; i++) {
////				double diff = (double)execution_times[i] - avg_time_ticks;
////					sum_of_squared_diffs += diff * diff;
////			}
////			double variance_ticks = sum_of_squared_diffs / NUM_MEASUREMENTS;
////			double std_dev_ticks = sqrt(variance_ticks);
////
////			// UART 출력
////			len = sprintf(tx_buffer, "\r\n------ USB sensing Time Stats ------\r\n");
////			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
////			len = sprintf(tx_buffer, "Average: %.3f ms\r\n", avg_time_ticks);
////			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
////			len = sprintf(tx_buffer, "Std Deviation: %.3f ms\r\n", std_dev_ticks);
////			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
////			len = sprintf(tx_buffer, "Minimum: %.3f ms\r\n", min_time_ticks);
////			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
////			len = sprintf(tx_buffer, "Maximum: %.3f ms\r\n", max_time_ticks);
////			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
////
////			// 다음 측정을 위해 카운터를 0으로 초기화
////			measurement_count = 0;
//		}
//	vTaskDelayUntil(&xLastWakeTime, xFrequency);
//}


//// LCD Task
// LCD Task: 16x2에 간단 메시지 주기적으로 출력
void vLCDTask(void *pvParameters)
{
    for (;;)
    {
        lcd_clear();
        lcd_put_cursor(0, 0);
        lcd_send_string("Machine conditio");
        lcd_put_cursor(1, 0);
        lcd_send_string("Machine conditio");

        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

//void vLCDTask(void *pvParameters)
//{
//	#define NUM_MEASUREMENTS 100
//	static int measurement_count = 0;
//	float execution_times[100];
//    for (;;)
//    {
//    	uint32_t start_time = DWT->CYCCNT;
//
//        lcd_clear();
//        lcd_put_cursor(0, 0);
//        lcd_send_string("Machine conditio");
//        lcd_put_cursor(1, 0);
//        lcd_send_string("Machine conditio");
//
//        if (measurement_count < NUM_MEASUREMENTS){
//			uint32_t end_time = DWT->CYCCNT;
//			uint32_t cycles = end_time - start_time;
//			execution_times[measurement_count] = (float)cycles * 1000.0f / (float)CPU_CLOCK_HZ;
//			measurement_count++;
//        }
//        if (measurement_count >= NUM_MEASUREMENTS){
//        	float  min_time_ticks = FLT_MAX;
//			float  max_time_ticks = 0.0f;
//			float  sum_time_ticks = 0.0f;
//			double std_dev_ticks = 0.0;
//			double variance_ticks = 0.0;
//
//			for (int i = 0; i < 100; i++)
//			{
//				float current_time = execution_times[i];
//				sum_time_ticks += current_time;
//				if (current_time < min_time_ticks) min_time_ticks = current_time;
//				if (current_time > max_time_ticks) max_time_ticks = current_time;
//			}
//
//			double avg_time_ticks = (double)sum_time_ticks / 100;
//
//			double sum_of_squared_diffs = 0.0;
//			for (int i = 0; i < 100; i++) {
//				double diff = (double)execution_times[i] - avg_time_ticks;
//				sum_of_squared_diffs += diff * diff;
//			}
//			variance_ticks = sum_of_squared_diffs / 100.0;
//			std_dev_ticks = sqrt(variance_ticks);
//
//			char tx_buffer[100];
//			int len = 0;
//
//			len = sprintf(tx_buffer, "------ LCD (Unit: ms) ------\r\n");
//			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
//
//			len = sprintf(tx_buffer, "Average:       %.3f ms\r\n", avg_time_ticks);
//			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
//
//			len = sprintf(tx_buffer, "Std Deviation: %.3f ms\r\n", std_dev_ticks);
//			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
//
//			len = sprintf(tx_buffer, "Minimum:       %.3f ms\r\n", min_time_ticks);
//			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
//
//			len = sprintf(tx_buffer, "Maximum:       %.3f ms\r\n", max_time_ticks);
//			HAL_UART_Transmit(&huart2, (uint8_t*)tx_buffer, len, HAL_MAX_DELAY);
//
//        	measurement_count = 0;
//        }
//        vTaskDelay(pdMS_TO_TICKS(50));
//    }
//}

// Model task
//void modelTask(void *pvParameters){
//
//    ai_handle frfconv = AI_HANDLE_NULL;
//    ai_error err;
//    ai_network_report report;
//
//    const ai_handle acts[] = { activations };
//    err = ai_frfconv_create_and_init(&frfconv, acts, NULL);
//    if (err.type != AI_ERROR_NONE) {
//       vPrintString("ai init_and_create error\n");
//    }
//
//    if (ai_frfconv_get_report(frfconv, &report) != true) {
//       vPrintString("ai get report error\n");
//    }
//
//    srand(1);
//    for (;;){
//		char buf[128];
//		for (int i = 0; i < AI_FRFCONV_IN_1_SIZE; i++) {
//			in_data[i] = (float)rand() / (float)RAND_MAX;
//		}
//
//
//		ai_i32 n_batch;
//
//		ai_input = &report.inputs[0];
//		ai_output = &report.outputs[0];
//
//		ai_input[0].data = AI_HANDLE_PTR(in_data);
//		ai_output[0].data = AI_HANDLE_PTR(out_data);
//
//		n_batch = ai_frfconv_run(frfconv, &ai_input[0], &ai_output[0]);
//		uint32_t end_time = DWT->CYCCNT;
//		uint32_t cycles = end_time - start_time;
//		if (n_batch != 1) {
//		   ai_error err = ai_frfconv_get_error(frfconv);
//			};
//
//		for (int i = 0; i < AI_FRFCONV_OUT_1_SIZE; i++) {
//			float y_val = (float)out_data[i];
//		}
////		vTaskDelay(pdMS_TO_TICKS(10));
//    }
//}

void vApplicationGetIdleTaskMemory( StaticTask_t **ppxIdleTaskTCBBuffer,
                                   StackType_t **ppxIdleTaskStackBuffer,
                                   uint32_t *pulIdleTaskStackSize ) {
  static StaticTask_t xIdleTaskTCB;
  static StackType_t uxIdleTaskStack[ configMINIMAL_STACK_SIZE ];

  *ppxIdleTaskTCBBuffer = &xIdleTaskTCB;
  *ppxIdleTaskStackBuffer = uxIdleTaskStack;
  *pulIdleTaskStackSize = configMINIMAL_STACK_SIZE;
}

void vApplicationGetTimerTaskMemory( StaticTask_t **ppxTimerTaskTCBBuffer,
                                    StackType_t **ppxTimerTaskStackBuffer,
                                    uint32_t *pulTimerTaskStackSize ) {
  static StaticTask_t xTimerTaskTCB;
  static StackType_t uxTimerTaskStack[ configTIMER_TASK_STACK_DEPTH ];

  *ppxTimerTaskTCBBuffer = &xTimerTaskTCB;
  *ppxTimerTaskStackBuffer = uxTimerTaskStack;
  *pulTimerTaskStackSize = configTIMER_TASK_STACK_DEPTH;
}


/**
  * @brief  24bit 수를 32bit 정수로 변환하는 함수
  */
int32_t convert24bitToInt32(uint8_t *p) {
    int32_t val = p[0] | (p[1] << 8) | (p[2] << 16);
    if (val & 0x800000) { // 부호 확장
        val |= 0xFF000000;
    }
    return val;
}

void vApplicationMallocFailedHook(void) {
    while(1);
}
/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
