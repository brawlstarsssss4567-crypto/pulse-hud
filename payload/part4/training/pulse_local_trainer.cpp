#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <objidl.h>
#include <propidl.h>
#include <commdlg.h>
#include <commctrl.h>
#include <gdiplus.h>
#include <winhttp.h>
#include <wincrypt.h>
#include <shlobj.h>
#include <shellapi.h>
#include <filesystem>
#include <vector>
#include <array>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <random>
#include <algorithm>
#include <atomic>
#include <thread>
#include <memory>
#include <cmath>
#include <ctime>
#include <stdexcept>
#include <iterator>
#include <cstdlib>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "ole32.lib")

namespace fs = std::filesystem;
using namespace Gdiplus;

static constexpr int SIDE = 64;
static constexpr int CHANNELS = 3;
static constexpr int PIXELS = SIDE * SIDE;
static constexpr int PARAMS = 3 * 3 * 3 * 3;
static constexpr UINT WM_APP_LOG = WM_APP + 10;
static constexpr UINT WM_APP_PROGRESS = WM_APP + 11;
static constexpr UINT WM_APP_DONE = WM_APP + 12;

enum ControlId {
    ID_CHOOSE = 1001, ID_START, ID_STOP, ID_OPEN_FOLDER,
    ID_EPOCHS, ID_PATCHES, ID_UPLOAD, ID_TOKEN, ID_SAVE_TOKEN,
    ID_TOKEN_HELP, ID_LOG, ID_PROGRESS, ID_COUNT
};

HWND g_main = nullptr;
HWND g_log = nullptr;
HWND g_progress = nullptr;
HWND g_count = nullptr;
HWND g_start = nullptr;
HWND g_stop = nullptr;
HWND g_choose = nullptr;
std::vector<std::wstring> g_selected;
std::atomic<bool> g_stopRequested{false};
bool g_training = false;
std::thread g_worker;
ULONG_PTR g_gdiplusToken = 0;
std::wstring g_lastRunDir;

void postLog(const std::wstring& s) {
    if (!g_main) return;
    auto* p = new std::wstring(s);
    if (!PostMessageW(g_main, WM_APP_LOG, 0, reinterpret_cast<LPARAM>(p))) delete p;
}
void postProgress(int value) {
    if (g_main) PostMessageW(g_main, WM_APP_PROGRESS, static_cast<WPARAM>(value), 0);
}
void appendLog(const std::wstring& s) {
    if (!g_log) return;
    SendMessageW(g_log, EM_SETSEL, static_cast<WPARAM>(-1), static_cast<LPARAM>(-1));
    std::wstring line = s + L"\r\n";
    SendMessageW(g_log, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(line.c_str()));
}
std::wstring appRoot() {
    PWSTR known = nullptr;
    std::wstring base = L".";
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &known)) && known) {
        base = known;
        CoTaskMemFree(known);
    }
    fs::path p(base);
    p /= L"PULSE";
    p /= L"LocalTrainer";
    fs::create_directories(p);
    return p.wstring();
}
std::wstring tokenPath() {
    fs::path p(appRoot());
    p /= L"github-token.dpapi";
    return p.wstring();
}
std::wstring makeRunId() {
    std::time_t now = std::time(nullptr);
    std::tm tmv{};
    localtime_s(&tmv, &now);
    std::wstringstream ss;
    ss << std::put_time(&tmv, L"%Y%m%d_%H%M%S");
    return ss.str();
}
std::string readText(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
bool writeText(const fs::path& path, const std::string& value) {
    std::ofstream f(path, std::ios::binary);
    f << value;
    return f.good();
}
std::string base64(const std::string& value) {
    DWORD needed = 0;
    if (!CryptBinaryToStringA(reinterpret_cast<const BYTE*>(value.data()),
        static_cast<DWORD>(value.size()), CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF, nullptr, &needed)) return {};
    std::string out(needed, '\0');
    if (!CryptBinaryToStringA(reinterpret_cast<const BYTE*>(value.data()),
        static_cast<DWORD>(value.size()), CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF, out.data(), &needed)) return {};
    if (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}
bool saveToken(const std::wstring& token) {
    if (token.size() < 20 || token.size() > 300) return false;
    for (wchar_t c : token) if (c <= 32 || c == L'"' || c == L'\\') return false;
    DATA_BLOB in{};
    in.pbData = reinterpret_cast<BYTE*>(const_cast<wchar_t*>(token.c_str()));
    in.cbData = static_cast<DWORD>((token.size() + 1) * sizeof(wchar_t));
    DATA_BLOB out{};
    if (!CryptProtectData(&in, L"PULSE GitHub token", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out)) return false;
    fs::path p(tokenPath());
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.pbData), out.cbData);
    LocalFree(out.pbData);
    return f.good();
}
std::wstring loadToken() {
    std::ifstream f(tokenPath(), std::ios::binary);
    if (!f) return {};
    std::vector<BYTE> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty()) return {};
    DATA_BLOB in{ static_cast<DWORD>(bytes.size()), bytes.data() };
    DATA_BLOB out{};
    if (!CryptUnprotectData(&in, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out)) return {};
    std::wstring token(reinterpret_cast<wchar_t*>(out.pbData));
    LocalFree(out.pbData);
    return token;
}
std::wstring controlText(HWND h) {
    int n = GetWindowTextLengthW(h);
    std::wstring s(static_cast<size_t>(n) + 1, L'\0');
    GetWindowTextW(h, s.data(), n + 1);
    s.resize(n);
    return s;
}
void setTrainingUi(bool active) {
    g_training = active;
    EnableWindow(g_start, !active);
    EnableWindow(g_choose, !active);
    EnableWindow(g_stop, active);
}
void openRunFolder() {
    std::wstring target = g_lastRunDir.empty() ? appRoot() : g_lastRunDir;
    ShellExecuteW(g_main, L"open", target.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

bool extractPixels(Bitmap& bitmap, std::vector<float>& out) {
    Rect rect(0, 0, SIDE, SIDE);
    BitmapData data{};
    if (bitmap.LockBits(&rect, ImageLockModeRead, PixelFormat32bppARGB, &data) != Ok) return false;
    out.resize(PIXELS * CHANNELS);
    for (int y = 0; y < SIDE; ++y) {
        const BYTE* row = reinterpret_cast<const BYTE*>(data.Scan0) + y * data.Stride;
        for (int x = 0; x < SIDE; ++x) {
            size_t i = (static_cast<size_t>(y) * SIDE + x) * 3;
            out[i + 0] = row[x * 4 + 2] / 255.0f;
            out[i + 1] = row[x * 4 + 1] / 255.0f;
            out[i + 2] = row[x * 4 + 0] / 255.0f;
        }
    }
    bitmap.UnlockBits(&data);
    return true;
}
struct ImageSource {
    std::wstring path;
    std::unique_ptr<Bitmap> bitmap;
};
struct Sample {
    std::vector<float> input;
    std::vector<float> target;
};
bool makeSample(Bitmap& source, std::mt19937& rng, Sample& sample) {
    UINT w = source.GetWidth(), h = source.GetHeight();
    if (w == 0 || h == 0 || source.GetLastStatus() != Ok) return false;
    UINT side = std::min(w, h);
    std::uniform_int_distribution<UINT> dx(0, w - side);
    std::uniform_int_distribution<UINT> dy(0, h - side);
    UINT sx = dx(rng), sy = dy(rng);

    Bitmap high(SIDE, SIDE, PixelFormat32bppARGB);
    Graphics gh(&high);
    gh.SetInterpolationMode(InterpolationModeHighQualityBicubic);
    gh.SetPixelOffsetMode(PixelOffsetModeHighQuality);
    if (gh.DrawImage(&source, Rect(0, 0, SIDE, SIDE), static_cast<INT>(sx), static_cast<INT>(sy),
        static_cast<INT>(side), static_cast<INT>(side), UnitPixel) != Ok) return false;

    Bitmap low(SIDE / 2, SIDE / 2, PixelFormat32bppARGB);
    Graphics gl(&low);
    gl.SetInterpolationMode(InterpolationModeHighQualityBicubic);
    gl.SetPixelOffsetMode(PixelOffsetModeHighQuality);
    if (gl.DrawImage(&high, Rect(0, 0, SIDE / 2, SIDE / 2), 0, 0, SIDE, SIDE, UnitPixel) != Ok) return false;

    Bitmap up(SIDE, SIDE, PixelFormat32bppARGB);
    Graphics gu(&up);
    gu.SetInterpolationMode(InterpolationModeHighQualityBicubic);
    gu.SetPixelOffsetMode(PixelOffsetModeHighQuality);
    if (gu.DrawImage(&low, Rect(0, 0, SIDE, SIDE), 0, 0, SIDE / 2, SIDE / 2, UnitPixel) != Ok) return false;

    return extractPixels(up, sample.input) && extractPixels(high, sample.target);
}
struct Model {
    std::array<float, PARAMS> w{};
    std::array<float, 3> b{};
    std::array<float, PARAMS> mw{}, vw{};
    std::array<float, 3> mb{}, vb{};
    unsigned long long step = 0;
};
inline size_t weightIndex(int ky, int kx, int ci, int co) {
    return static_cast<size_t>(((ky * 3 + kx) * 3 + ci) * 3 + co);
}
inline float clamp01(float x) { return std::max(0.0f, std::min(1.0f, x)); }
float predictPixel(const Model& m, const std::vector<float>& x, int px, int py, int co) {
    float v = x[(static_cast<size_t>(py) * SIDE + px) * 3 + co] + m.b[co];
    for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
        int iy = std::clamp(py + ky - 1, 0, SIDE - 1);
        int ix = std::clamp(px + kx - 1, 0, SIDE - 1);
        size_t in = (static_cast<size_t>(iy) * SIDE + ix) * 3;
        for (int ci = 0; ci < 3; ++ci)
            v += x[in + ci] * m.w[weightIndex(ky, kx, ci, co)];
    }
    return clamp01(v);
}
void trainSample(Model& m, const Sample& s, float learningRate) {
    std::array<double, PARAMS> gw{};
    std::array<double, 3> gb{};
    const double scale = 2.0 / static_cast<double>(PIXELS * CHANNELS);
    for (int y = 0; y < SIDE; ++y) for (int x = 0; x < SIDE; ++x) {
        size_t out = (static_cast<size_t>(y) * SIDE + x) * 3;
        for (int co = 0; co < 3; ++co) {
            float raw = s.input[out + co] + m.b[co];
            for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
                int iy = std::clamp(y + ky - 1, 0, SIDE - 1);
                int ix = std::clamp(x + kx - 1, 0, SIDE - 1);
                size_t in = (static_cast<size_t>(iy) * SIDE + ix) * 3;
                for (int ci = 0; ci < 3; ++ci)
                    raw += s.input[in + ci] * m.w[weightIndex(ky, kx, ci, co)];
            }
            float pred = clamp01(raw);
            double grad = (raw > 0.0f && raw < 1.0f) ? (2.0 * (pred - s.target[out + co]) * scale) : 0.0;
            gb[co] += grad;
            if (grad == 0.0) continue;
            for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
                int iy = std::clamp(y + ky - 1, 0, SIDE - 1);
                int ix = std::clamp(x + kx - 1, 0, SIDE - 1);
                size_t in = (static_cast<size_t>(iy) * SIDE + ix) * 3;
                for (int ci = 0; ci < 3; ++ci)
                    gw[weightIndex(ky, kx, ci, co)] += grad * s.input[in + ci];
            }
        }
    }
    ++m.step;
    const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1.0e-8f;
    const double c1 = 1.0 - std::pow(beta1, static_cast<double>(m.step));
    const double c2 = 1.0 - std::pow(beta2, static_cast<double>(m.step));
    for (int i = 0; i < PARAMS; ++i) {
        float g = static_cast<float>(gw[i]);
        m.mw[i] = beta1 * m.mw[i] + (1.0f - beta1) * g;
        m.vw[i] = beta2 * m.vw[i] + (1.0f - beta2) * g * g;
        float mh = static_cast<float>(m.mw[i] / c1);
        float vh = static_cast<float>(m.vw[i] / c2);
        m.w[i] -= learningRate * mh / (std::sqrt(vh) + epsilon);
    }
    for (int i = 0; i < 3; ++i) {
        float g = static_cast<float>(gb[i]);
        m.mb[i] = beta1 * m.mb[i] + (1.0f - beta1) * g;
        m.vb[i] = beta2 * m.vb[i] + (1.0f - beta2) * g * g;
        float mh = static_cast<float>(m.mb[i] / c1);
        float vh = static_cast<float>(m.vb[i] / c2);
        m.b[i] -= learningRate * mh / (std::sqrt(vh) + epsilon);
    }
}
double psnrFor(const Model& m, const std::vector<Sample>& set, bool useModel) {
    if (set.empty()) return 0.0;
    long double error = 0.0;
    unsigned long long count = 0;
    for (const auto& s : set) for (int y = 0; y < SIDE; ++y) for (int x = 0; x < SIDE; ++x) {
        size_t i = (static_cast<size_t>(y) * SIDE + x) * 3;
        for (int c = 0; c < 3; ++c) {
            float v = useModel ? predictPixel(m, s.input, x, y, c) : s.input[i + c];
            double d = static_cast<double>(v - s.target[i + c]);
            error += d * d;
            ++count;
        }
    }
    double mse = static_cast<double>(error / std::max<unsigned long long>(1, count));
    return mse <= 1.0e-12 ? 120.0 : 10.0 * std::log10(1.0 / mse);
}
std::string number(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(6) << v;
    return s.str();
}
std::string modelJson(const Model& m) {
    std::ostringstream s;
    s << "{\n"
      << "  \"format\": \"pulse.sr.rgb-conv3x3.v1\",\n"
      << "  \"experimental\": true,\n"
      << "  \"scale\": 2,\n"
      << "  \"input\": \"bicubic-upscaled RGB float32 in [0,1]\",\n"
      << "  \"output\": \"clamp(input + conv3x3(input) + bias, 0, 1)\",\n"
      << "  \"kernel_layout\": \"[kernel_y][kernel_x][input_channel][output_channel]\",\n"
      << "  \"weights\": [";
    for (int i = 0; i < PARAMS; ++i) { if (i) s << ", "; s << number(m.w[i]); }
    s << "],\n  \"bias\": [";
    for (int i = 0; i < 3; ++i) { if (i) s << ", "; s << number(m.b[i]); }
    s << "]\n}\n";
    return s.str();
}
bool saveModel(const fs::path& path, const Model& m) {
    return writeText(path, modelJson(m));
}
bool uploadFile(const std::wstring& token, const std::string& remotePath,
    const std::string& content, const std::wstring& branch, const std::wstring& message) {
    std::string encoded = base64(content);
    if (encoded.empty() && !content.empty()) return false;
    std::wstring apiPath = L"/repos/brawlstarsssss4567-crypto/pulse-hud/contents/";
    for (char c : remotePath) apiPath.push_back(static_cast<wchar_t>(c));
    std::string body = "{\"message\":\"";
    for (wchar_t c : message) body.push_back(static_cast<char>(c < 128 ? c : '?'));
    body += "\",\"content\":\"" + encoded + "\",\"branch\":\"";
    for (wchar_t c : branch) body.push_back(static_cast<char>(c < 128 ? c : '?'));
    body += "\"}";
    HINTERNET session = WinHttpOpen(L"PULSE-Local-Trainer/1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) return false;
    WinHttpSetTimeouts(session, 10000, 10000, 30000, 30000);
    HINTERNET connect = WinHttpConnect(session, L"api.github.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    if (!connect) { WinHttpCloseHandle(session); return false; }
    HINTERNET request = WinHttpOpenRequest(connect, L"PUT", apiPath.c_str(), nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE);
    if (!request) { WinHttpCloseHandle(connect); WinHttpCloseHandle(session); return false; }
    std::wstring headers = L"Authorization: Bearer " + token +
        L"\r\nAccept: application/vnd.github+json\r\nContent-Type: application/json\r\n"
        L"X-GitHub-Api-Version: 2022-11-28\r\n";
    BOOL ok = WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(-1),
        body.data(), static_cast<DWORD>(body.size()), static_cast<DWORD>(body.size()), 0);
    if (ok) ok = WinHttpReceiveResponse(request, nullptr);
    DWORD status = 0, size = sizeof(status);
    if (ok) WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connect);
    WinHttpCloseHandle(session);
    return ok && (status == 201 || status == 200);
}
std::string makeReport(int epochs, int imageCount, int trainImages, int valImages,
    double basePsnr, double finalPsnr, bool stopped, const std::wstring& runId) {
    std::string rid;
    for (wchar_t c : runId) rid.push_back(static_cast<char>(c));
    std::ostringstream s;
    s << "{\n"
      << "  \"project\": \"PULSE: Black Hole\",\n"
      << "  \"trainer\": \"PULSE Local Trainer\",\n"
      << "  \"model_format\": \"pulse.sr.rgb-conv3x3.v1\",\n"
      << "  \"experimental\": true,\n"
      << "  \"device\": \"CPU\",\n"
      << "  \"run_id\": \"" << rid << "\",\n"
      << "  \"selected_images\": " << imageCount << ",\n"
      << "  \"train_source_images\": " << trainImages << ",\n"
      << "  \"validation_source_images\": " << valImages << ",\n"
      << "  \"epochs_requested\": " << epochs << ",\n"
      << "  \"stopped_early\": " << (stopped ? "true" : "false") << ",\n"
      << "  \"validation_bicubic_psnr_db\": " << number(basePsnr) << ",\n"
      << "  \"validation_model_psnr_db\": " << number(finalPsnr) << ",\n"
      << "  \"psnr_delta_db\": " << number(finalPsnr - basePsnr) << ",\n"
      << "  \"raw_photos_uploaded\": false\n"
      << "}\n";
    return s.str();
}
void trainingWorker(std::vector<std::wstring> paths, int epochs, int patchesPerImage, bool autoUpload) {
    bool stopped = false;
    double baseline = 0.0, finalScore = 0.0;
    std::wstring runId = makeRunId();
    fs::path runDir(appRoot());
    runDir /= L"runs";
    runDir /= runId;
    fs::create_directories(runDir);
    g_lastRunDir = runDir.wstring();

    try {
        postLog(L"Подготовка локального набора фотографий...");
        std::vector<ImageSource> images;
        for (const auto& p : paths) {
            auto bmp = std::make_unique<Bitmap>(p.c_str());
            if (bmp->GetLastStatus() != Ok || bmp->GetWidth() < 16 || bmp->GetHeight() < 16) {
                postLog(L"Пропуск изображения, которое не удалось прочитать.");
                continue;
            }
            ImageSource item;
            item.path = p;
            item.bitmap = std::move(bmp);
            images.push_back(std::move(item));
        }
        if (images.size() < 5) throw std::runtime_error("Need at least five readable images for a separate validation split.");

        std::vector<size_t> order(images.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::mt19937 splitRng(static_cast<unsigned>(std::time(nullptr)));
        std::shuffle(order.begin(), order.end(), splitRng);
        size_t valCount = std::max<size_t>(1, images.size() / 5);
        if (valCount >= images.size()) valCount = 1;
        std::vector<size_t> trainIds(order.begin(), order.end() - static_cast<std::ptrdiff_t>(valCount));
        std::vector<size_t> valIds(order.end() - static_cast<std::ptrdiff_t>(valCount), order.end());

        std::mt19937 rng(static_cast<unsigned>(GetTickCount64()));
        std::vector<Sample> validation;
        for (size_t id : valIds) for (int n = 0; n < 3; ++n) {
            Sample sample;
            if (makeSample(*images[id].bitmap, rng, sample)) validation.push_back(std::move(sample));
        }
        if (validation.empty()) throw std::runtime_error("Could not create validation samples from the selected photos.");

        Model model;
        baseline = psnrFor(model, validation, false);
        std::ofstream csv(runDir / L"metrics.csv", std::ios::binary);
        csv << "epoch,validation_bicubic_psnr_db,validation_model_psnr_db,delta_psnr_db,training_samples\n";
        int completed = 0;
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            if (g_stopRequested.load()) { stopped = true; break; }
            int trained = 0;
            for (size_t id : trainIds) {
                for (int n = 0; n < patchesPerImage; ++n) {
                    if (g_stopRequested.load()) { stopped = true; break; }
                    Sample sample;
                    if (makeSample(*images[id].bitmap, rng, sample)) {
                        trainSample(model, sample, 0.0030f);
                        ++trained;
                    }
                }
                if (stopped) break;
            }
            if (trained == 0 && !stopped) throw std::runtime_error("No training patches were generated.");
            finalScore = psnrFor(model, validation, true);
            ++completed;
            csv << epoch << "," << number(baseline) << "," << number(finalScore) << ","
                << number(finalScore - baseline) << "," << trained << "\n";
            csv.flush();
            saveModel(runDir / L"model.json", model);
            postLog(L"Эпоха " + std::to_wstring(epoch) + L"/" + std::to_wstring(epochs) +
                L": PSNR bicubic " + std::to_wstring(baseline) + L" dB; модель " +
                std::to_wstring(finalScore) + L" dB; разница " +
                std::to_wstring(finalScore - baseline) + L" dB.");
            postProgress(static_cast<int>(100.0 * epoch / epochs));
            if (stopped) break;
        }
        csv.close();
        if (completed == 0) throw std::runtime_error("Training was stopped before the first epoch completed.");
        std::string report = makeReport(epochs, static_cast<int>(images.size()),
            static_cast<int>(trainIds.size()), static_cast<int>(valIds.size()),
            baseline, finalScore, stopped, runId);
        writeText(runDir / L"report.json", report);
        saveModel(runDir / L"model.json", model);

        if (autoUpload) {
            std::wstring token = loadToken();
            if (token.empty()) {
                postLog(L"Автоотправка пропущена: сначала сохрани GitHub-токен кнопкой «Сохранить токен».");
            } else {
                postLog(L"Отправляю модель, метрики и отчёт в ветку pulse-black-hole-foundation...");
                std::string remoteBase = "training-runs/" + std::string(runId.begin(), runId.end()) + "/";
                bool a = uploadFile(token, remoteBase + "model.json", readText(runDir / L"model.json"),
                    L"pulse-black-hole-foundation", L"Add PULSE local trainer model");
                bool b = uploadFile(token, remoteBase + "metrics.csv", readText(runDir / L"metrics.csv"),
                    L"pulse-black-hole-foundation", L"Add PULSE local trainer metrics");
                bool c = uploadFile(token, remoteBase + "report.json", report,
                    L"pulse-black-hole-foundation", L"Add PULSE local trainer report");
                if (a && b && c) postLog(L"Готово: 3 файла опубликованы в PULSE-репозитории.");
                else postLog(L"Не все файлы удалось отправить. Локальная копия сохранена; проверь токен и права Contents: Read and write.");
            }
        }
        postLog(L"Результаты сохранены: " + runDir.wstring());
        postLog(L"Важно: это экспериментальная пространственная модель 3x3, не готовая DLSS/ONNX-модель.");
    }
    catch (const std::exception& e) {
        std::string msg = e.what();
        postLog(L"Ошибка: " + std::wstring(msg.begin(), msg.end()));
    }
    catch (...) {
        postLog(L"Неизвестная ошибка обучения. Локальные файлы, созданные до ошибки, сохранены.");
    }
    postProgress(100);
    PostMessageW(g_main, WM_APP_DONE, stopped ? 1 : 0, 0);
}
void chooseImages() {
    std::vector<wchar_t> buffer(65536, L'\0');
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_main;
    ofn.lpstrFilter = L"Фотографии\0*.jpg;*.jpeg;*.png;*.bmp;*.gif;*.tif;*.tiff\0Все файлы\0*.*\0";
    ofn.lpstrFile = buffer.data();
    ofn.nMaxFile = static_cast<DWORD>(buffer.size());
    ofn.Flags = OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    ofn.lpstrTitle = L"Выбери не менее 5 фотографий для обучения";
    if (!GetOpenFileNameW(&ofn)) return;
    std::wstring first(buffer.data());
    std::vector<std::wstring> chosen;
    size_t pos = first.size() + 1;
    if (buffer[pos] == L'\0') {
        chosen.push_back(first);
    } else {
        fs::path dir(first);
        while (pos < buffer.size() && buffer[pos] != L'\0') {
            fs::path file = dir / std::wstring(buffer.data() + pos);
            chosen.push_back(file.wstring());
            pos += wcslen(buffer.data() + pos) + 1;
        }
    }
    g_selected = std::move(chosen);
    SetWindowTextW(g_count, (L"Выбрано фотографий: " + std::to_wstring(g_selected.size()) +
        L" (минимум 5)").c_str());
    appendLog(L"Выбрано файлов: " + std::to_wstring(g_selected.size()));
}
void startTraining() {
    if (g_training) return;
    if (g_selected.size() < 5) {
        MessageBoxW(g_main, L"Выбери минимум 5 фотографий: часть пойдёт на обучение, отдельная часть — на проверку качества.",
            L"PULSE Local Trainer", MB_ICONINFORMATION);
        return;
    }
    int epochs = _wtoi(controlText(GetDlgItem(g_main, ID_EPOCHS)).c_str());
    int patches = _wtoi(controlText(GetDlgItem(g_main, ID_PATCHES)).c_str());
    epochs = std::clamp(epochs, 1, 50);
    patches = std::clamp(patches, 1, 20);
    bool autoUpload = IsDlgButtonChecked(g_main, ID_UPLOAD) == BST_CHECKED;
    g_stopRequested = false;
    SendMessageW(g_progress, PBM_SETPOS, 0, 0);
    setTrainingUi(true);
    appendLog(L"Старт: CPU, " + std::to_wstring(epochs) + L" эпох, " +
        std::to_wstring(patches) + L" фрагментов на фото за эпоху.");
    if (g_worker.joinable()) g_worker.join();
    g_worker = std::thread(trainingWorker, g_selected, epochs, patches, autoUpload);
}
LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE: {
        HFONT font = static_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
        auto make = [&](DWORD ex, LPCWSTR cls, LPCWSTR text, DWORD style,
            int x, int y, int w, int h, int id) -> HWND {
            HWND c = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style,
                x, y, w, h, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                GetModuleHandleW(nullptr), nullptr);
            if (c) SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
            return c;
        };
        make(0, L"STATIC", L"PULSE: BLACK HOLE  |  LOCAL CPU TRAINER", SS_LEFT, 20, 15, 650, 28, 0);
        g_choose = make(0, L"BUTTON", L"1. Выбрать фотографии", BS_PUSHBUTTON, 20, 55, 210, 32, ID_CHOOSE);
        g_count = make(0, L"STATIC", L"Фотографии не выбраны (нужно минимум 5)", SS_LEFT, 245, 62, 480, 22, ID_COUNT);
        make(0, L"STATIC", L"Эпохи:", SS_LEFT, 20, 105, 55, 22, 0);
        make(WS_EX_CLIENTEDGE, L"EDIT", L"10", ES_NUMBER | ES_AUTOHSCROLL, 78, 101, 55, 25, ID_EPOCHS);
        make(0, L"STATIC", L"Фрагментов на фото за эпоху:", SS_LEFT, 155, 105, 205, 22, 0);
        make(WS_EX_CLIENTEDGE, L"EDIT", L"4", ES_NUMBER | ES_AUTOHSCROLL, 365, 101, 55, 25, ID_PATCHES);
        g_start = make(0, L"BUTTON", L"2. НАЧАТЬ ОБУЧЕНИЕ", BS_PUSHBUTTON, 20, 145, 210, 38, ID_START);
        g_stop = make(0, L"BUTTON", L"Остановить", BS_PUSHBUTTON, 245, 145, 120, 38, ID_STOP);
        EnableWindow(g_stop, FALSE);
        make(0, PROGRESS_CLASSW, L"", PBS_SMOOTH, 20, 195, 705, 20, ID_PROGRESS);
        g_progress = GetDlgItem(hwnd, ID_PROGRESS);
        make(0, L"BUTTON", L"Открыть папку результатов", BS_PUSHBUTTON, 20, 230, 210, 30, ID_OPEN_FOLDER);
        make(0, L"BUTTON", L"Сохранить GitHub-токен", BS_PUSHBUTTON, 470, 318, 205, 28, ID_SAVE_TOKEN);
        make(0, L"STATIC", L"GitHub fine-grained token (сохраняется в Windows DPAPI):", SS_LEFT, 20, 285, 600, 22, 0);
        make(WS_EX_CLIENTEDGE, L"EDIT", L"", ES_PASSWORD | ES_AUTOHSCROLL, 20, 310, 430, 28, ID_TOKEN);
        make(0, L"BUTTON", L"Где создать токен", BS_PUSHBUTTON, 20, 345, 160, 27, ID_TOKEN_HELP);
        make(0, L"BUTTON", L"Автоматически отправить модель + отчёт в GitHub после обучения",
            BS_AUTOCHECKBOX | WS_TABSTOP, 200, 347, 520, 25, ID_UPLOAD);
        g_log = make(WS_EX_CLIENTEDGE, L"EDIT", L"Готово. Выбери фотографии. Исходные фото останутся на этом компьютере.\r\n",
            ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, 20, 390, 705, 145, ID_LOG);
        appendLog(L"Репозиторий: brawlstarsssss4567-crypto/pulse-hud");
        appendLog(L"Ветка: pulse-black-hole-foundation");
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case ID_CHOOSE: chooseImages(); return 0;
        case ID_START: startTraining(); return 0;
        case ID_STOP:
            g_stopRequested = true;
            appendLog(L"Запрошена остановка. Текущий фрагмент завершится, затем обучение сохранится.");
            return 0;
        case ID_OPEN_FOLDER: openRunFolder(); return 0;
        case ID_SAVE_TOKEN: {
            std::wstring token = controlText(GetDlgItem(hwnd, ID_TOKEN));
            if (saveToken(token)) {
                SetWindowTextW(GetDlgItem(hwnd, ID_TOKEN), L"");
                appendLog(L"GitHub-токен зашифрован и сохранён локально через Windows DPAPI.");
                MessageBoxW(hwnd, L"Токен сохранён в зашифрованном виде для текущей учётной записи Windows.",
                    L"PULSE Local Trainer", MB_ICONINFORMATION);
            } else {
                MessageBoxW(hwnd, L"Токен не сохранён. Проверь, что вставлен корректный fine-grained token без пробелов.",
                    L"PULSE Local Trainer", MB_ICONWARNING);
            }
            return 0;
        }
        case ID_TOKEN_HELP:
            ShellExecuteW(hwnd, L"open", L"https://github.com/settings/personal-access-tokens/new", nullptr, nullptr, SW_SHOWNORMAL);
            return 0;
        }
        break;
    case WM_APP_LOG: {
        std::unique_ptr<std::wstring> p(reinterpret_cast<std::wstring*>(lParam));
        if (p) appendLog(*p);
        return 0;
    }
    case WM_APP_PROGRESS:
        SendMessageW(g_progress, PBM_SETPOS, wParam, 0);
        return 0;
    case WM_APP_DONE:
        if (g_worker.joinable()) g_worker.join();
        setTrainingUi(false);
        appendLog(wParam ? L"Обучение остановлено пользователем. Промежуточные результаты сохранены."
                         : L"Цикл обучения завершён.");
        return 0;
    case WM_CLOSE:
        if (g_training) {
            g_stopRequested = true;
            if (g_worker.joinable()) g_worker.join();
        }
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    SetProcessDPIAware();
    GdiplusStartupInput gdiplusStartupInput;
    if (GdiplusStartup(&g_gdiplusToken, &gdiplusStartupInput, nullptr) != Ok) {
        MessageBoxW(nullptr, L"Не удалось инициализировать обработку изображений Windows.", L"PULSE", MB_ICONERROR);
        return 1;
    }
    INITCOMMONCONTROLSEX icc{ sizeof(icc), ICC_PROGRESS_CLASS };
    InitCommonControlsEx(&icc);
    const wchar_t CLASS_NAME[] = L"PULSELocalTrainerWindow";
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = CLASS_NAME;
    if (!RegisterClassExW(&wc)) return 1;
    HWND hwnd = CreateWindowExW(0, CLASS_NAME, L"PULSE Local Trainer — автономное обучение",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 765, 590, nullptr, nullptr, instance, nullptr);
    if (!hwnd) return 1;
    g_main = hwnd;
    ShowWindow(hwnd, show);
    UpdateWindow(hwnd);
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    GdiplusShutdown(g_gdiplusToken);
    return static_cast<int>(msg.wParam);
}
