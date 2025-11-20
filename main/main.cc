#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_camera.h"
#include "driver/gpio.h"
#include "esp_heap_caps.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"
#include "centroids.h"   // gerado pelo seu notebook

// ==============================
// CONFIGURAÇÕES
// ==============================
#define IMG_WIDTH   224
#define IMG_HEIGHT  224
#define IMG_CHANNEL 3

static const char* TAG = "FACEREC";

// Tensor arena (ajustar se faltar memória)
static const int kTensorArenaSize = 300 * 1024;
static uint8_t* tensor_arena = NULL;

// Interpreter
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor;
TfLiteTensor* output_tensor;

// ==============================================================
// 🔵 NORMALIZAÇÃO  (preprocess_input = [-1,1])
// ==============================================================
static inline float normalize_pixel(uint8_t p) {
    // MobileNetV2 (preprocess_input do Keras):
    // x = (x / 127.5) - 1 → faixa [-1, 1]
    return (float)p / 127.5f - 1.0f;
}

// ==============================================================
// 🔵 REDIMENSIONAMENTO NEAREST-NEIGHBOR PARA 224×224
// ==============================================================
void resize_nearest(uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    for (int y = 0; y < dh; y++) {
        int sy = y * sh / dh;
        for (int x = 0; x < dw; x++) {
            int sx = x * sw / dw;

            int src_index = (sy * sw + sx) * 3;
            int dst_index = (y * dw + x) * 3;

            dst[dst_index + 0] = src[src_index + 0];
            dst[dst_index + 1] = src[src_index + 1];
            dst[dst_index + 2] = src[src_index + 2];
        }
    }
}

// ==============================================================
// 🔵 DISTÂNCIA EUCLIDIANA PARA CENTRÓIDES
// ==============================================================
float euclidean_distance(const float* a, const float* b, int size) {
    float sum = 0;
    for (int i = 0; i < size; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sqrt(sum);
}

// ==============================================================
// 🔵 IDENTIFICAÇÃO DE PESSOA PELO EMBEDDING
// ==============================================================
const char* recognize_face(float* emb) {
    float best_dist = 9999;
    int best_idx = -1;

    for (int i = 0; i < NUM_CLASSES; i++) {
        float d = euclidean_distance(emb, centroids[i], EMB_SIZE);
        if (d < best_dist) {
            best_dist = d;
            best_idx = i;
        }
    }

    ESP_LOGI(TAG, "Distância mínima: %.3f (threshold: %.3f)", best_dist, THRESHOLD);

    if (best_dist > THRESHOLD) {
        return "UNKNOWN";
    }

    return labels[best_idx];
}

// ==============================================================
// 🔵 CAPTURA E PROCESSA UMA IMAGEM
// ==============================================================
void run_inference() {
    ESP_LOGI(TAG, "Capturando imagem...");
    camera_fb_t* fb = esp_camera_fb_get();

    if (!fb) {
        ESP_LOGE(TAG, "Erro ao capturar imagem!");
        return;
    }

    static uint8_t rgb888[160*120*3];  // QQVGA
    fmt2rgb888(fb->buf, fb->len, fb->format, rgb888);

    // Redimensionar buffer para 224×224
    static uint8_t resized[IMG_WIDTH * IMG_HEIGHT * 3];
    resize_nearest(fb->buf, fb->width, fb->height, resized, IMG_WIDTH, IMG_HEIGHT);

    esp_camera_fb_return(fb);

    // Preencher tensor
    for (int i = 0; i < IMG_WIDTH * IMG_HEIGHT * IMG_CHANNEL; i++) {
        input_tensor->data.f[i] = normalize_pixel(resized[i]);
    }

    // Rodar modelo
    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Erro durante Invoke()");
        return;
    }

    float* embedding = output_tensor->data.f;

    // Identificar
    const char* result = recognize_face(embedding);
    ESP_LOGI(TAG, "RESULTADO: %s", result);
}

// ==============================================================
// 🔵 SETUP DO TFLITE + LOOP
// ==============================================================
extern "C" void app_main() {
    ESP_LOGI(TAG, "Inicializando câmera...");

    camera_config_t cam_cfg = {
        .pin_pwdn  = -1,
        .pin_reset = -1,
        .pin_xclk = 10,
        .pin_sccb_sda = 40,
        .pin_sccb_scl = 39,

        .pin_d7 = 48,
        .pin_d6 = 11,
        .pin_d5 = 12,
        .pin_d4 = 14,
        .pin_d3 = 16,
        .pin_d2 = 18,
        .pin_d1 = 17,
        .pin_d0 = 15,

        .pin_vsync = 38,
        .pin_href  = 47,
        .pin_pclk  = 13,

        .xclk_freq_hz = 20000000,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,

        .pixel_format = PIXFORMAT_RGB565,   
        .frame_size = FRAMESIZE_QQVGA,     
        .jpeg_quality = 10,
        .fb_count = 2,
        .fb_location = CAMERA_FB_IN_PSRAM,   // PSRAM p/ buffers da câmera
        .grab_mode = CAMERA_GRAB_LATEST,

        .sccb_i2c_port = 0,                  // porta I2C padrão para câmera
    };

    // Força uso da PSRAM para buffers da câmera
    esp_camera_sensor_get()->set_reg(esp_camera_sensor_get(), 0xff, 0xff, 1);

    esp_err_t cam_err = esp_camera_init(&cam_cfg);
    if (cam_err != ESP_OK) {
        ESP_LOGE(TAG, "Erro ao iniciar câmera: %s", esp_err_to_name(cam_err));
        return;
    }

    ESP_LOGI(TAG, "Câmera inicializada com sucesso!");

    ESP_LOGI(TAG, "Alocando TensorArena na PSRAM...");
    tensor_arena = (uint8_t*) heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);

    if (!tensor_arena) {
        ESP_LOGE(TAG, "FALHA ao alocar arena!");
        return;
    }

    ESP_LOGI(TAG, "TensorArena OK (%d KB)", kTensorArenaSize / 1024);

    ESP_LOGI(TAG, "Inicializando modelo TFLite...");

    model = tflite::GetModel(model_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Modelo incompatível!");
        return;
    }

    static tflite::MicroMutableOpResolver<12> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddAveragePool2D();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddAdd();
    resolver.AddMul();
    resolver.AddRelu6();

    interpreter = new tflite::MicroInterpreter(
        model, resolver, tensor_arena, kTensorArenaSize);

    interpreter->AllocateTensors();

    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    ESP_LOGI(TAG, "TFLite inicializado!");

    while (true) {
        run_inference();
        vTaskDelay(2000 / portTICK_PERIOD_MS);
    }
}
