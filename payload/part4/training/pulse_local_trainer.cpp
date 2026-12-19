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
#include <cwctype>
#include <cwchar>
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
static constexpr UINT WM_APP_LIBRARY_DONE = WM_APP + 13;
static constexpr size_t LIBRARY_PAGE_SIZE = 30;
static constexpr size_t LIBRARY_SCAN_LIMIT = 10000;
static constexpr size_t MAX_TRAIN_IMAGES = 128;

enum ControlId {
    ID_CHOOSE = 1001, ID_START, ID_STOP, ID_OPEN_FOLDER,
    ID_EPOCHS, ID_PATCHES, ID_UPLOAD, ID_TOKEN, ID_SAVE_TOKEN,
    ID_TOKEN_HELP, ID_LOG, ID_PROGRESS, ID_COUNT,
    ID_BRAND = 2000, ID_SUBTITLE, ID_DATA_TITLE, ID_DATA_HINT,
    ID_TRAIN_TITLE, ID_EPOCH_LABEL, ID_PATCH_LABEL, ID_LOG_TITLE,
    ID_STATUS_TITLE, ID_STATUS_VALUE, ID_STATUS_HINT, ID_SYNC_TITLE,
    ID_SYNC_HINT, ID_TOKEN_LABEL, ID_TOKEN_STATUS, ID_UPLOAD_HINT,
    ID_TAB_TRAIN = 2100, ID_TAB_LIBRARY, ID_LIBRARY_TITLE,
    ID_LIBRARY_HINT, ID_LIBRARY_FOLDER, ID_LIBRARY_BROWSE,
    ID_LIBRARY_SCAN, ID_LIBRARY_LIST, ID_LIBRARY_PREV,
    ID_LIBRARY_NEXT, ID_LIBRARY_ADD, ID_LIBRARY_INFO,
    ID_LIBRARY_SELECTED, ID_LIBRARY_STATUS
};

HWND g_main = nullptr;
HWND g_log = nullptr;
HWND g_progress = nullptr;
HWND g_count = nullptr;
HWND g_start = nullptr;
HWND g_stop = nullptr;
HWND g_choose = nullptr;
HWND g_tabTrain = nullptr;
HWND g_tabLibrary = nullptr;
HWND g_libraryList = nullptr;
HWND g_libraryFolder = nullptr;
HWND g_libraryInfo = nullptr;
HWND g_librarySelected = nullptr;
HWND g_libraryStatus = nullptr;
HWND g_statusValue = nullptr;
HWND g_tokenStatus = nullptr;
HWND g_upload = nullptr;
HWND g_epochEdit = nullptr;
HWND g_patchEdit = nullptr;
HWND g_tokenEdit = nullptr;
HWND g_progressText = nullptr;
HBRUSH g_backgroundBrush = nullptr;
HIMAGELIST g_libraryImages = nullptr;
std::vector<std::wstring> g_libraryFiles;
std::vector<std::wstring> g_librarySelectedPaths;
std::wstring g_libraryRoot;
std::thread g_libraryWorker;
std::atomic<bool> g_libraryScanning{false};
std::atomic<bool> g_libraryCancel{false};
size_t g_libraryPage = 0;
enum class TrainerPage { Training, Library };
TrainerPage g_activePage = TrainerPage::Training;
HBRUSH g_editBrush = nullptr;
HFONT g_fontBody = nullptr;
HFONT g_fontSmall = nullptr;
HFONT g_fontHeading = nullptr;
HFONT g_fontBrand = nullptr;
int g_progressValue = 0;
int g_clientWidth = 1000;
int g_clientHeight = 720;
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
    if (g_start) EnableWindow(g_start, !active);
    if (g_choose) EnableWindow(g_choose, !active);
    if (g_stop) EnableWindow(g_stop, active);
    if (g_statusValue) SetWindowTextW(g_statusValue, active ? L"ОБУЧЕНИЕ ВЫПОЛНЯЕТСЯ" : L"ГОТОВО К РАБОТЕ");
    if (g_main) InvalidateRect(g_main, nullptr, FALSE);
}
void openRunFolder() {
    std::wstring target = g_lastRunDir.empty() ? appRoot() : g_lastRunDir;
    ShellExecuteW(g_main, L"open", target.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

std::wstring envPath(const wchar_t* name) {
    DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (!needed) return {};
    std::wstring value(needed, L'\0');
    GetEnvironmentVariableW(name, value.data(), needed);
    if (!value.empty() && value.back() == L'\0') value.pop_back();
    return value;
}
bool isImageFile(const fs::path& path) {
    std::wstring ext = path.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), towlower);
    return ext == L".jpg" || ext == L".jpeg" || ext == L".png" ||
        ext == L".bmp" || ext == L".tif" || ext == L".tiff" || ext == L".gif";
}
bool isValidationFolderName(const std::wstring& name) {
    std::wstring lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), towlower);
    return lower == L"val" || lower == L"valid" || lower == L"validation" ||
        lower == L"test" || lower == L"testing" || lower == L"benchmark" ||
        lower == L"x2" || lower == L"x4" || lower == L"validation_set";
}
std::wstring defaultLibraryPath() {
    std::vector<fs::path> candidates;
    candidates.emplace_back(L"D:\\PULSE\\lucid-dataset");
    std::wstring profile = envPath(L"USERPROFILE");
    if (!profile.empty()) candidates.emplace_back(fs::path(profile) / L"PULSE" / L"lucid-dataset");
    std::wstring local = envPath(L"LOCALAPPDATA");
    if (!local.empty()) candidates.emplace_back(fs::path(local) / L"PULSE" / L"datasets" / L"lucid");
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::is_directory(candidate / L"train", ec) || fs::is_directory(candidate, ec))
            return candidate.wstring();
    }
    return {};
}
std::wstring chooseFolderDialog(HWND owner, const std::wstring& initial) {
    BROWSEINFOW bi{};
    bi.hwndOwner = owner;
    bi.lpszTitle = L"Выбери папку с локальной базой изображений PULSE";
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX;
    PIDLIST_ABSOLUTE pid = SHBrowseForFolderW(&bi);
    if (!pid) return {};
    std::vector<wchar_t> path(32768, L'\0');
    std::wstring result;
    if (SHGetPathFromIDListW(pid, path.data())) result = path.data();
    CoTaskMemFree(pid);
    (void)initial;
    return result;
}
void updateLibraryCounts() {
    if (g_libraryInfo) {
        std::wstring label = L"Найдено изображений: " + std::to_wstring(g_libraryFiles.size()) +
            L"  ·  Страница " + std::to_wstring(g_libraryFiles.empty() ? 0 : g_libraryPage + 1) +
            L" из " + std::to_wstring(g_libraryFiles.empty() ? 0 :
                (g_libraryFiles.size() + LIBRARY_PAGE_SIZE - 1) / LIBRARY_PAGE_SIZE);
        SetWindowTextW(g_libraryInfo, label.c_str());
    }
    if (g_librarySelected) {
        std::wstring label = L"Выбрано на странице: " + std::to_wstring(
            g_libraryList ? ListView_GetSelectedCount(g_libraryList) : 0) +
            L"  ·  Добавлено к обучению: " + std::to_wstring(g_selected.size()) + L" / 128";
        SetWindowTextW(g_librarySelected, label.c_str());
    }
    if (g_libraryList) {
        size_t pages = (g_libraryFiles.size() + LIBRARY_PAGE_SIZE - 1) / LIBRARY_PAGE_SIZE;
        EnableWindow(GetDlgItem(g_main, ID_LIBRARY_PREV), g_libraryPage > 0);
        EnableWindow(GetDlgItem(g_main, ID_LIBRARY_NEXT), pages > 0 && g_libraryPage + 1 < pages);
    }
}
void populateLibraryPage() {
    if (!g_libraryList) return;
    ListView_DeleteAllItems(g_libraryList);
    if (g_libraryImages) {
        ImageList_Destroy(g_libraryImages);
        g_libraryImages = nullptr;
    }
    g_libraryImages = ImageList_Create(112, 78, ILC_COLOR32 | ILC_MASK, 32, 8);
    ListView_SetImageList(g_libraryList, g_libraryImages, LVSIL_NORMAL);
    size_t start = g_libraryPage * LIBRARY_PAGE_SIZE;
    size_t end = std::min(g_libraryFiles.size(), start + LIBRARY_PAGE_SIZE);
    for (size_t index = start; index < end; ++index) {
        Bitmap source(g_libraryFiles[index].c_str());
        HBITMAP thumbHandle = nullptr;
        Bitmap thumb(112, 78, PixelFormat32bppARGB);
        Graphics graphics(&thumb);
        graphics.Clear(Color(255, 24, 30, 39));
        graphics.SetInterpolationMode(InterpolationModeHighQualityBicubic);
        if (source.GetLastStatus() == Ok && source.GetWidth() > 0 && source.GetHeight() > 0) {
            REAL scale = std::min(108.0f / source.GetWidth(), 74.0f / source.GetHeight());
            REAL dw = std::max(1.0f, source.GetWidth() * scale);
            REAL dh = std::max(1.0f, source.GetHeight() * scale);
            REAL dx = (112.0f - dw) / 2.0f;
            REAL dy = (78.0f - dh) / 2.0f;
            graphics.DrawImage(&source, RectF(dx, dy, dw, dh));
        }
        thumb.GetHBITMAP(Color(255, 24, 30, 39), &thumbHandle);
        int imageIndex = thumbHandle ? ImageList_Add(g_libraryImages, thumbHandle, nullptr) : -1;
        if (thumbHandle) DeleteObject(thumbHandle);

        fs::path filePath(g_libraryFiles[index]);
        std::wstring label = filePath.filename().wstring();
        if (label.size() > 30) label = label.substr(0, 27) + L"...";
        LVITEMW item{};
        item.mask = LVIF_TEXT | LVIF_IMAGE | LVIF_PARAM;
        item.iItem = static_cast<int>(index - start);
        item.iImage = imageIndex;
        item.lParam = static_cast<LPARAM>(index);
        item.pszText = label.data();
        ListView_InsertItem(g_libraryList, &item);
    }
    updateLibraryCounts();
}
void scanLibrary() {
    if (g_libraryScanning.load()) return;
    std::wstring selectedRoot = controlText(g_libraryFolder);
    if (selectedRoot.empty()) selectedRoot = defaultLibraryPath();
    if (selectedRoot.empty()) {
        MessageBoxW(g_main,
            L"Сначала укажи папку с локальной базой. Например, D:\\PULSE\\lucid-dataset. Если внутри есть папка train, будет показано только её содержимое.",
            L"PULSE Image Library", MB_ICONINFORMATION);
        return;
    }
    fs::path root(selectedRoot);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        MessageBoxW(g_main, L"Указанная папка не существует или недоступна.", L"PULSE Image Library", MB_ICONWARNING);
        return;
    }
    if (isValidationFolderName(root.filename().wstring())) {
        MessageBoxW(g_main, L"Папки validation / val / test / benchmark не используются для обучения. Выбери корень датасета или папку train.",
            L"PULSE Image Library", MB_ICONWARNING);
        return;
    }
    if (fs::is_directory(root / L"train", ec)) root /= L"train";
    g_libraryRoot = root.wstring();
    SetWindowTextW(g_libraryFolder, g_libraryRoot.c_str());
    if (g_libraryList) ListView_DeleteAllItems(g_libraryList);
    g_libraryFiles.clear();
    g_libraryPage = 0;
    g_libraryScanning = true;
    g_libraryCancel = false;
    SetWindowTextW(g_libraryStatus, L"Сканирование папки…");
    appendLog(L"Сканирование локальной библиотеки изображений: " + g_libraryRoot);
    if (g_libraryWorker.joinable()) g_libraryWorker.join();
    g_libraryWorker = std::thread([](std::wstring folder) {
        auto* found = new std::vector<std::wstring>();
        std::error_code ec2;
        fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec2), end;
        for (; it != end && found->size() < LIBRARY_SCAN_LIMIT && !g_libraryCancel.load(); it.increment(ec2)) {
            if (ec2) { ec2.clear(); continue; }
            if (it->is_symlink(ec2)) {
                if (it->is_directory(ec2)) it.disable_recursion_pending();
                continue;
            }
            if (it->is_directory(ec2) && isValidationFolderName(it->path().filename().wstring())) {
                it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec2) || !isImageFile(it->path())) continue;
            found->push_back(it->path().wstring());
        }
        std::sort(found->begin(), found->end());
        if (!g_main || !PostMessageW(g_main, WM_APP_LIBRARY_DONE, 0, reinterpret_cast<LPARAM>(found))) {
            delete found;
        }
    }, g_libraryRoot);
}
void setActivePage(TrainerPage page) {
    g_activePage = page;
    const int trainingIds[] = {
        ID_DATA_TITLE, ID_CHOOSE, ID_COUNT, ID_DATA_HINT, ID_TRAIN_TITLE,
        ID_EPOCH_LABEL, ID_EPOCHS, ID_PATCH_LABEL, ID_PATCHES, ID_START, ID_STOP,
        ID_PROGRESS, ID_LOG_TITLE, ID_LOG, ID_STATUS_TITLE, ID_STATUS_VALUE,
        ID_STATUS_HINT, ID_OPEN_FOLDER, ID_SYNC_TITLE, ID_SYNC_HINT, ID_TOKEN_LABEL,
        ID_TOKEN, ID_SAVE_TOKEN, ID_TOKEN_HELP, ID_UPLOAD, ID_TOKEN_STATUS
    };
    const int libraryIds[] = {
        ID_LIBRARY_TITLE, ID_LIBRARY_HINT, ID_LIBRARY_FOLDER, ID_LIBRARY_BROWSE,
        ID_LIBRARY_SCAN, ID_LIBRARY_LIST, ID_LIBRARY_PREV, ID_LIBRARY_NEXT,
        ID_LIBRARY_ADD, ID_LIBRARY_INFO, ID_LIBRARY_SELECTED, ID_LIBRARY_STATUS
    };
    for (int id : trainingIds) ShowWindow(GetDlgItem(g_main, id),
        page == TrainerPage::Training ? SW_SHOW : SW_HIDE);
    for (int id : libraryIds) ShowWindow(GetDlgItem(g_main, id),
        page == TrainerPage::Library ? SW_SHOW : SW_HIDE);
    InvalidateRect(g_main, nullptr, TRUE);
}
void chooseLibraryFolder() {
    std::wstring folder = chooseFolderDialog(g_main, g_libraryRoot);
    if (folder.empty()) return;
    SetWindowTextW(g_libraryFolder, folder.c_str());
    scanLibrary();
}
void addLibrarySelectionToTraining() {
    if (!g_libraryList) return;
    int item = -1;
    int added = 0;
    while ((item = ListView_GetNextItem(g_libraryList, item, LVNI_SELECTED)) != -1) {
        LVITEMW info{};
        info.mask = LVIF_PARAM;
        info.iItem = item;
        if (!ListView_GetItem(g_libraryList, &info)) continue;
        size_t index = static_cast<size_t>(info.lParam);
        if (index >= g_libraryFiles.size()) continue;
        const auto& path = g_libraryFiles[index];
        if (std::find(g_selected.begin(), g_selected.end(), path) == g_selected.end() &&
            g_selected.size() < MAX_TRAIN_IMAGES) {
            g_selected.push_back(path);
            ++added;
        }
    }
    updateLibraryCounts();
    if (g_selected.size() >= MAX_TRAIN_IMAGES)
        appendLog(L"Достигнут лимит лёгкого тренера: 128 изображений на запуск.");
    if (added > 0) {
        appendLog(L"Из библиотеки добавлено к обучению: " + std::to_wstring(added));
        setActivePage(TrainerPage::Training);
        SetWindowTextW(g_count, (L"Выбрано изображений для обучения: " +
            std::to_wstring(g_selected.size())).c_str());
    } else {
        MessageBoxW(g_main, L"Выдели одно или несколько изображений в галерее.", L"PULSE Image Library", MB_ICONINFORMATION);
    }
}

HWND makeUiControl(HWND parent, DWORD ex, LPCWSTR cls, LPCWSTR text, DWORD style,
    int id, HFONT font) {
    HWND h = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style,
        0, 0, 10, 10, parent, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
        GetModuleHandleW(nullptr), nullptr);
    if (h && font) SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
    return h;
}
HWND makeLabel(HWND parent, LPCWSTR text, int id, HFONT font = nullptr) {
    return makeUiControl(parent, WS_EX_TRANSPARENT, L"STATIC", text,
        SS_LEFT | SS_NOPREFIX | SS_CENTERIMAGE, id, font ? font : g_fontBody);
}
void roundedRect(Graphics& graphics, const RectF& r, float radius, const Color& color) {
    GraphicsPath path;
    path.AddArc(r.X, r.Y, radius * 2, radius * 2, 180.0f, 90.0f);
    path.AddArc(r.GetRight() - radius * 2, r.Y, radius * 2, radius * 2, 270.0f, 90.0f);
    path.AddArc(r.GetRight() - radius * 2, r.GetBottom() - radius * 2, radius * 2, radius * 2, 0.0f, 90.0f);
    path.AddArc(r.X, r.GetBottom() - radius * 2, radius * 2, radius * 2, 90.0f, 90.0f);
    path.CloseFigure();
    SolidBrush brush(color);
    graphics.FillPath(&brush, &path);
}
void drawTrainerBackground(HDC hdc, int width, int height) {
    Graphics graphics(hdc);
    graphics.SetSmoothingMode(SmoothingModeAntiAlias);
    graphics.SetCompositingQuality(CompositingQualityHighQuality);
    SolidBrush background(Color(255, 10, 13, 18));
    graphics.FillRectangle(&background, 0, 0, width, height);

    // Restrained orange ambient light; all content remains on a neutral dark surface.
    SolidBrush ambient(Color(20, 230, 91, 48));
    graphics.FillEllipse(&ambient, width - 260, -65, 250, 210);
    Pen headerLine(Color(255, 48, 57, 68), 1.0f);
    graphics.DrawLine(&headerLine, 24, 112, width - 24, 112);
    Pen accent(Color(255, 238, 100, 54), 3.0f);
    graphics.DrawLine(&accent, 24, 110, 178, 110);

    const int margin = 24;
    const int rightW = 340;
    const int gap = 18;
    const int leftW = std::max(540, width - margin * 2 - rightW - gap);
    const int rightX = margin + leftW + gap;
    const REAL left = static_cast<REAL>(margin);
    const REAL right = static_cast<REAL>(rightX);
    const REAL leftWidth = static_cast<REAL>(leftW);
    const REAL rightWidth = static_cast<REAL>(rightW);
    const Color card(255, 22, 28, 36);

    if (g_activePage == TrainerPage::Training) {
        roundedRect(graphics, RectF(left, 122, leftWidth, 126), 14.0f, card);
        roundedRect(graphics, RectF(left, 260, leftWidth, 158), 14.0f, card);
        roundedRect(graphics, RectF(left, 430, leftWidth, static_cast<REAL>(std::max(190, height - 454))),
            14.0f, card);
        roundedRect(graphics, RectF(right, 122, rightWidth, 174), 14.0f, card);
        roundedRect(graphics, RectF(right, 308, rightWidth, static_cast<REAL>(std::max(380, height - 332))),
            14.0f, card);
    } else {
        roundedRect(graphics, RectF(left, 122, leftWidth, static_cast<REAL>(std::max(580, height - 146))),
            14.0f, card);
        roundedRect(graphics, RectF(right, 122, rightWidth, static_cast<REAL>(std::max(580, height - 146))),
            14.0f, card);
    }

    // Brand orbit mark.
    Pen orbit(Color(255, 236, 104, 55), 2.2f);
    graphics.DrawEllipse(&orbit, width - 76, 30, 30, 30);
    Pen orbit2(Color(180, 236, 104, 55), 1.2f);
    graphics.DrawEllipse(&orbit2, width - 84, 37, 46, 16);
    SolidBrush core(Color(255, 246, 119, 62));
    graphics.FillEllipse(&core, width - 65, 40, 8, 8);

    if (g_activePage == TrainerPage::Training && g_progressValue > 0) {
        int barX = margin + 18 + 385;
        int barY = 404;
        int barW = std::max(80, leftW - 421);
        roundedRect(graphics, RectF(static_cast<REAL>(barX), static_cast<REAL>(barY),
            static_cast<REAL>(barW), 6.0f), 3.0f, Color(255, 43, 52, 63));
        roundedRect(graphics, RectF(static_cast<REAL>(barX), static_cast<REAL>(barY),
            std::max(4.0f, static_cast<REAL>(barW) * g_progressValue / 100.0f), 6.0f),
            3.0f, Color(255, 240, 104, 54));
    }
}
void layoutTrainerControls(HWND hwnd) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    g_clientWidth = w;
    g_clientHeight = h;
    const int margin = 24, rightW = 340, gap = 18;
    int leftW = std::max(540, w - margin * 2 - rightW - gap);
    int rightX = margin + leftW + gap;
    auto place = [](HWND control, int x, int y, int width, int height) {
        if (control) MoveWindow(control, x, y, std::max(1, width), std::max(1, height), TRUE);
    };

    place(GetDlgItem(hwnd, ID_BRAND), 26, 14, 640, 42);
    place(GetDlgItem(hwnd, ID_SUBTITLE), 28, 55, 760, 23);
    place(g_tabTrain, 24, 78, 150, 30);
    place(g_tabLibrary, 184, 78, 194, 30);

    // Training page — fixed card rhythm, controls never overlap.
    place(GetDlgItem(hwnd, ID_DATA_TITLE), margin + 18, 132, leftW - 36, 28);
    place(g_choose, margin + 18, 174, 206, 40);
    place(g_count, margin + 246, 174, leftW - 266, 28);
    place(GetDlgItem(hwnd, ID_DATA_HINT), margin + 246, 204, leftW - 266, 31);

    place(GetDlgItem(hwnd, ID_TRAIN_TITLE), margin + 18, 270, leftW - 36, 28);
    place(GetDlgItem(hwnd, ID_EPOCH_LABEL), margin + 18, 318, 58, 30);
    place(g_epochEdit, margin + 78, 316, 72, 36);
    place(GetDlgItem(hwnd, ID_PATCH_LABEL), margin + 176, 318, 176, 30);
    place(g_patchEdit, margin + 360, 316, 72, 36);
    place(g_start, margin + 18, 366, 210, 42);
    place(g_stop, margin + 242, 366, 128, 42);
    place(g_progressText, margin + 388, 371, leftW - 410, 28);

    int logY = 430;
    int logH = std::max(190, h - 454);
    place(GetDlgItem(hwnd, ID_LOG_TITLE), margin + 18, logY + 10, leftW - 36, 28);
    place(g_log, margin + 18, logY + 43, leftW - 36, logH - 58);

    place(GetDlgItem(hwnd, ID_STATUS_TITLE), rightX + 18, 136, rightW - 36, 28);
    place(g_statusValue, rightX + 18, 174, rightW - 36, 28);
    place(GetDlgItem(hwnd, ID_STATUS_HINT), rightX + 18, 207, rightW - 36, 42);
    place(GetDlgItem(hwnd, ID_OPEN_FOLDER), rightX + 18, 254, rightW - 36, 32);

    int syncH = std::max(380, h - 332);
    place(GetDlgItem(hwnd, ID_SYNC_TITLE), rightX + 18, 322, rightW - 36, 28);
    place(GetDlgItem(hwnd, ID_SYNC_HINT), rightX + 18, 356, rightW - 36, 50);
    place(GetDlgItem(hwnd, ID_TOKEN_LABEL), rightX + 18, 414, rightW - 36, 22);
    place(g_tokenEdit, rightX + 18, 442, rightW - 36, 36);
    place(GetDlgItem(hwnd, ID_SAVE_TOKEN), rightX + 18, 490, rightW - 36, 36);
    place(GetDlgItem(hwnd, ID_TOKEN_HELP), rightX + 18, 534, rightW - 36, 32);
    place(g_upload, rightX + 18, 576, rightW - 36, 42);
    place(g_tokenStatus, rightX + 18, 626, rightW - 36, std::max(32, syncH - 330));

    // Image library page.
    place(GetDlgItem(hwnd, ID_LIBRARY_TITLE), margin + 18, 136, leftW - 36, 30);
    place(GetDlgItem(hwnd, ID_LIBRARY_HINT), margin + 18, 169, leftW - 36, 28);
    place(g_libraryFolder, margin + 18, 211, leftW - 330, 34);
    place(GetDlgItem(hwnd, ID_LIBRARY_BROWSE), margin + leftW - 302, 209, 136, 38);
    place(GetDlgItem(hwnd, ID_LIBRARY_SCAN), margin + leftW - 154, 209, 136, 38);
    place(g_libraryList, margin + 18, 258, leftW - 36, std::max(300, h - 354));
    place(GetDlgItem(hwnd, ID_LIBRARY_PREV), margin + 18, h - 82, 124, 36);
    place(GetDlgItem(hwnd, ID_LIBRARY_NEXT), margin + 152, h - 82, 124, 36);

    place(GetDlgItem(hwnd, ID_LIBRARY_INFO), rightX + 18, 146, rightW - 36, 58);
    place(GetDlgItem(hwnd, ID_LIBRARY_SELECTED), rightX + 18, 220, rightW - 36, 58);
    place(GetDlgItem(hwnd, ID_LIBRARY_ADD), rightX + 18, 296, rightW - 36, 48);
    place(g_libraryStatus, rightX + 18, 366, rightW - 36, std::max(180, h - 520));
}
void drawOwnerButton(const DRAWITEMSTRUCT* item) {
    if (!item || !item->hwndItem) return;
    Graphics graphics(item->hDC);
    graphics.SetSmoothingMode(SmoothingModeAntiAlias);
    RECT r = item->rcItem;
    RectF box(static_cast<REAL>(r.left + 1), static_cast<REAL>(r.top + 1),
        static_cast<REAL>(r.right - r.left - 2), static_cast<REAL>(r.bottom - r.top - 2));
    int id = GetDlgCtrlID(item->hwndItem);
    bool disabled = (item->itemState & ODS_DISABLED) != 0;
    bool pressed = (item->itemState & ODS_SELECTED) != 0;
    Color fill(255, 43, 52, 65);
    Color text(255, 235, 239, 244);
    if (id == ID_START || id == ID_LIBRARY_ADD) {
        fill = Color(255, 224, 91, 45); text = Color(255, 255, 255, 255);
    }
    else if (id == ID_STOP) { fill = Color(255, 64, 42, 38); text = Color(255, 255, 213, 203); }
    else if (id == ID_SAVE_TOKEN || id == ID_LIBRARY_BROWSE || id == ID_LIBRARY_SCAN) {
        fill = Color(255, 52, 62, 75);
    }
    else if (id == ID_TOKEN_HELP || id == ID_OPEN_FOLDER || id == ID_LIBRARY_PREV ||
        id == ID_LIBRARY_NEXT) { fill = Color(255, 36, 45, 57); }
    else if (id == ID_TAB_TRAIN || id == ID_TAB_LIBRARY) {
        bool active = (id == ID_TAB_TRAIN && g_activePage == TrainerPage::Training) ||
            (id == ID_TAB_LIBRARY && g_activePage == TrainerPage::Library);
        fill = active ? Color(255, 224, 91, 45) : Color(255, 29, 36, 46);
        text = active ? Color(255, 255, 255, 255) : Color(255, 173, 184, 197);
    }
    if (pressed) fill = Color(255, 105, 61, 43);
    if (disabled) { fill = Color(255, 37, 42, 50); text = Color(255, 118, 126, 137); }
    std::wstring label(256, L'\0');
    GetWindowTextW(item->hwndItem, label.data(), static_cast<int>(label.size()));
    label.resize(wcsnlen_s(label.c_str(), label.size()));
    SolidBrush textBrush(text);
    Font font(L"Segoe UI", 10.0f, FontStyleBold, UnitPoint);
    if (id == ID_UPLOAD) {
        roundedRect(graphics, box, 7.0f, Color(255, 31, 39, 49));
        RectF checkBox(box.X + 10, box.Y + (box.Height - 18.0f) / 2.0f, 18.0f, 18.0f);
        roundedRect(graphics, checkBox, 4.0f,
            SendMessageW(item->hwndItem, BM_GETCHECK, 0, 0) == BST_CHECKED
                ? Color(255, 232, 99, 52) : Color(255, 52, 62, 75));
        if (SendMessageW(item->hwndItem, BM_GETCHECK, 0, 0) == BST_CHECKED) {
            Pen check(Color(255, 255, 255, 255), 2.0f);
            graphics.DrawLine(&check, checkBox.X + 4, checkBox.Y + 9,
                checkBox.X + 7, checkBox.Y + 13);
            graphics.DrawLine(&check, checkBox.X + 7, checkBox.Y + 13,
                checkBox.X + 14, checkBox.Y + 5);
        }
        RectF textRect(box.X + 36, box.Y + 2, box.Width - 44, box.Height - 4);
        StringFormat format;
        format.SetAlignment(StringAlignmentNear);
        format.SetLineAlignment(StringAlignmentCenter);
        format.SetTrimming(StringTrimmingEllipsisWord);
        graphics.DrawString(label.c_str(), static_cast<INT>(label.size()), &font,
            textRect, &format, &textBrush);
    } else {
        roundedRect(graphics, box, 8.0f, fill);
        RectF textRect(box.X + 8, box.Y + 2, box.Width - 16, box.Height - 4);
        StringFormat format;
        format.SetAlignment(StringAlignmentCenter);
        format.SetLineAlignment(StringAlignmentCenter);
        graphics.DrawString(label.c_str(), static_cast<INT>(label.size()), &font,
            textRect, &format, &textBrush);
    }

}
LRESULT onControlColor(HWND hwnd, HDC hdc, UINT message) {
    if (message == WM_CTLCOLOREDIT) {
        SetTextColor(hdc, RGB(239, 243, 248));
        SetBkColor(hdc, RGB(29, 36, 46));
        return reinterpret_cast<LRESULT>(g_editBrush);
    }
    if (message == WM_CTLCOLORSTATIC) {
        SetBkMode(hdc, TRANSPARENT);
        int id = GetDlgCtrlID(hwnd);
        COLORREF color = RGB(180, 190, 202);
        if (id == ID_BRAND) color = RGB(247, 247, 249);
        else if (id == ID_DATA_TITLE || id == ID_TRAIN_TITLE || id == ID_LOG_TITLE ||
            id == ID_STATUS_TITLE || id == ID_SYNC_TITLE) color = RGB(246, 247, 249);
        else if (id == ID_STATUS_VALUE) color = g_training ? RGB(255, 166, 112) : RGB(132, 218, 164);
        else if (id == ID_TOKEN_STATUS) color = RGB(153, 165, 179);
        SetTextColor(hdc, color);
        // Keep static labels transparent so they sit directly on the card surface.
        return reinterpret_cast<LRESULT>(GetStockObject(NULL_BRUSH));
    }
    return reinterpret_cast<LRESULT>(g_backgroundBrush);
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
            if (chosen.size() >= MAX_TRAIN_IMAGES) break;
        }
    }
    if (chosen.size() > MAX_TRAIN_IMAGES) chosen.resize(MAX_TRAIN_IMAGES);
    g_selected = std::move(chosen);
    SetWindowTextW(g_count, (L"Выбрано изображений для обучения: " +
        std::to_wstring(g_selected.size()) + L" / 128").c_str());
    appendLog(L"Выбрано файлов: " + std::to_wstring(g_selected.size()));
}
void startTraining() {
    if (g_training) return;
    if (g_selected.size() < 5) {
        MessageBoxW(g_main, L"Сначала выбери минимум 5 фотографий. Отдельная часть изображений используется только для проверки качества.",
            L"PULSE Local Trainer", MB_ICONINFORMATION);
        return;
    }
    int epochs = _wtoi(controlText(g_epochEdit).c_str());
    int patches = _wtoi(controlText(g_patchEdit).c_str());
    epochs = std::clamp(epochs, 1, 50);
    patches = std::clamp(patches, 1, 20);
    bool autoUpload = IsDlgButtonChecked(g_main, ID_UPLOAD) == BST_CHECKED;
    g_stopRequested = false;
    g_progressValue = 0;
    if (g_progressText) SetWindowTextW(g_progressText, L"0% · ПОДГОТОВКА");
    InvalidateRect(g_main, nullptr, FALSE);
    setTrainingUi(true);
    appendLog(L"Старт: CPU, " + std::to_wstring(epochs) + L" эпох, " +
        std::to_wstring(patches) + L" фрагментов на фото за эпоху.");
    if (g_worker.joinable()) g_worker.join();
    g_worker = std::thread(trainingWorker, g_selected, epochs, patches, autoUpload);
}
LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE: {
        g_main = hwnd;
        g_backgroundBrush = CreateSolidBrush(RGB(10, 13, 18));
        g_editBrush = CreateSolidBrush(RGB(29, 36, 46));
        g_fontBody = CreateFontW(-18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g_fontSmall = CreateFontW(-15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g_fontHeading = CreateFontW(-22, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g_fontBrand = CreateFontW(-32, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

        HWND brand = makeLabel(hwnd, L"PULSE  /  LOCAL TRAINER", ID_BRAND, g_fontBrand);
        HWND subtitle = makeLabel(hwnd, L"ЛОКАЛЬНОЕ ОБУЧЕНИЕ И БИБЛИОТЕКА ИЗОБРАЖЕНИЙ", ID_SUBTITLE, g_fontSmall);
        g_tabTrain = makeUiControl(hwnd, 0, L"BUTTON", L"ОБУЧЕНИЕ",
            BS_OWNERDRAW | WS_TABSTOP, ID_TAB_TRAIN, g_fontBody);
        g_tabLibrary = makeUiControl(hwnd, 0, L"BUTTON", L"БИБЛИОТЕКА ИЗОБРАЖЕНИЙ",
            BS_OWNERDRAW | WS_TABSTOP, ID_TAB_LIBRARY, g_fontBody);

        // Training page controls.
        HWND dataTitle = makeLabel(hwnd, L"01  ·  ДАННЫЕ ОБУЧЕНИЯ", ID_DATA_TITLE, g_fontHeading);
        g_choose = makeUiControl(hwnd, 0, L"BUTTON", L"ВЫБРАТЬ ФОТО",
            BS_OWNERDRAW | WS_TABSTOP, ID_CHOOSE, g_fontBody);
        g_count = makeLabel(hwnd, L"Фотографии не выбраны", ID_COUNT, g_fontBody);
        HWND dataHint = makeLabel(hwnd, L"Минимум 5 фото. Исходники остаются на ноутбуке.",
            ID_DATA_HINT, g_fontSmall);

        HWND trainTitle = makeLabel(hwnd, L"02  ·  ПАРАМЕТРЫ ОБУЧЕНИЯ", ID_TRAIN_TITLE, g_fontHeading);
        HWND epochLabel = makeLabel(hwnd, L"Эпохи", ID_EPOCH_LABEL, g_fontBody);
        g_epochEdit = makeUiControl(hwnd, WS_EX_CLIENTEDGE, L"EDIT", L"10",
            ES_NUMBER | ES_AUTOHSCROLL | WS_TABSTOP, ID_EPOCHS, g_fontBody);
        HWND patchLabel = makeLabel(hwnd, L"Фрагментов на фото", ID_PATCH_LABEL, g_fontBody);
        g_patchEdit = makeUiControl(hwnd, WS_EX_CLIENTEDGE, L"EDIT", L"4",
            ES_NUMBER | ES_AUTOHSCROLL | WS_TABSTOP, ID_PATCHES, g_fontBody);
        g_start = makeUiControl(hwnd, 0, L"BUTTON", L"ЗАПУСТИТЬ ОБУЧЕНИЕ",
            BS_OWNERDRAW | WS_TABSTOP, ID_START, g_fontBody);
        g_stop = makeUiControl(hwnd, 0, L"BUTTON", L"ОСТАНОВИТЬ",
            BS_OWNERDRAW | WS_TABSTOP, ID_STOP, g_fontBody);
        EnableWindow(g_stop, FALSE);
        g_progressText = makeLabel(hwnd, L"ОЖИДАНИЕ · 0%", ID_PROGRESS, g_fontSmall);
        HWND logTitle = makeLabel(hwnd, L"03  ·  ЖУРНАЛ ОБУЧЕНИЯ", ID_LOG_TITLE, g_fontHeading);
        g_log = makeUiControl(hwnd, WS_EX_CLIENTEDGE, L"EDIT",
            L"Готово к работе. Выбери фотографии или открой библиотеку изображений.\r\n",
            ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, ID_LOG, g_fontSmall);

        HWND statusTitle = makeLabel(hwnd, L"СОСТОЯНИЕ", ID_STATUS_TITLE, g_fontHeading);
        g_statusValue = makeLabel(hwnd, L"ГОТОВО К РАБОТЕ", ID_STATUS_VALUE, g_fontBody);
        HWND statusHint = makeLabel(hwnd, L"Обработка выполняется локально на CPU. Данные не отправляются без твоего разрешения.",
            ID_STATUS_HINT, g_fontSmall);
        HWND openFolder = makeUiControl(hwnd, 0, L"BUTTON", L"ПАПКА РЕЗУЛЬТАТОВ",
            BS_OWNERDRAW | WS_TABSTOP, ID_OPEN_FOLDER, g_fontSmall);

        HWND syncTitle = makeLabel(hwnd, L"GITHUB SYNC", ID_SYNC_TITLE, g_fontHeading);
        HWND syncHint = makeLabel(hwnd, L"Отправляй веса и метрики в рабочую ветку PULSE. Фотографии не загружаются.",
            ID_SYNC_HINT, g_fontSmall);
        HWND tokenLabel = makeLabel(hwnd, L"FINE-GRAINED TOKEN", ID_TOKEN_LABEL, g_fontSmall);
        g_tokenEdit = makeUiControl(hwnd, WS_EX_CLIENTEDGE, L"EDIT", L"",
            ES_PASSWORD | ES_AUTOHSCROLL | WS_TABSTOP, ID_TOKEN, g_fontBody);
        HWND saveTokenButton = makeUiControl(hwnd, 0, L"BUTTON", L"СОХРАНИТЬ ТОКЕН",
            BS_OWNERDRAW | WS_TABSTOP, ID_SAVE_TOKEN, g_fontSmall);
        HWND tokenHelp = makeUiControl(hwnd, 0, L"BUTTON", L"СОЗДАТЬ ТОКЕН",
            BS_OWNERDRAW | WS_TABSTOP, ID_TOKEN_HELP, g_fontSmall);
        g_upload = makeUiControl(hwnd, 0, L"BUTTON", L"АВТООТПРАВКА РЕЗУЛЬТАТОВ В GITHUB",
            BS_AUTOCHECKBOX | BS_OWNERDRAW | WS_TABSTOP, ID_UPLOAD, g_fontSmall);
        g_tokenStatus = makeLabel(hwnd, L"Токен хранится локально в зашифрованном виде Windows.",
            ID_TOKEN_STATUS, g_fontSmall);

        // Image library page. It reads local dataset folders and never downloads
        // or copies the underlying photographs.
        HWND libraryTitle = makeLabel(hwnd, L"БИБЛИОТЕКА PULSE", ID_LIBRARY_TITLE, g_fontHeading);
        HWND libraryHint = makeLabel(hwnd,
            L"Локальные изображения с миниатюрами. В train доступны данные для обучения; val/test исключены.",
            ID_LIBRARY_HINT, g_fontSmall);
        g_libraryFolder = makeUiControl(hwnd, WS_EX_CLIENTEDGE, L"EDIT", L"",
            ES_AUTOHSCROLL | ES_READONLY | WS_TABSTOP, ID_LIBRARY_FOLDER, g_fontSmall);
        HWND browseButton = makeUiControl(hwnd, 0, L"BUTTON", L"ВЫБРАТЬ ПАПКУ",
            BS_OWNERDRAW | WS_TABSTOP, ID_LIBRARY_BROWSE, g_fontSmall);
        HWND scanButton = makeUiControl(hwnd, 0, L"BUTTON", L"СКАНИРОВАТЬ",
            BS_OWNERDRAW | WS_TABSTOP, ID_LIBRARY_SCAN, g_fontSmall);
        g_libraryList = makeUiControl(hwnd, WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"",
            LVS_ICON | LVS_AUTOARRANGE | LVS_SHOWSELALWAYS | WS_TABSTOP,
            ID_LIBRARY_LIST, g_fontSmall);
        ListView_SetExtendedListViewStyle(g_libraryList,
            LVS_EX_DOUBLEBUFFER | LVS_EX_BORDERSELECT | LVS_EX_INFOTIP);
        ListView_SetBkColor(g_libraryList, RGB(22, 28, 36));
        ListView_SetTextBkColor(g_libraryList, RGB(22, 28, 36));
        ListView_SetTextColor(g_libraryList, RGB(229, 235, 242));
        HWND previousButton = makeUiControl(hwnd, 0, L"BUTTON", L"← НАЗАД",
            BS_OWNERDRAW | WS_TABSTOP, ID_LIBRARY_PREV, g_fontSmall);
        HWND nextButton = makeUiControl(hwnd, 0, L"BUTTON", L"ДАЛЕЕ →",
            BS_OWNERDRAW | WS_TABSTOP, ID_LIBRARY_NEXT, g_fontSmall);
        HWND addButton = makeUiControl(hwnd, 0, L"BUTTON", L"ДОБАВИТЬ В ОБУЧЕНИЕ",
            BS_OWNERDRAW | WS_TABSTOP, ID_LIBRARY_ADD, g_fontBody);
        g_libraryInfo = makeLabel(hwnd, L"Изображения ещё не загружены.", ID_LIBRARY_INFO, g_fontBody);
        g_librarySelected = makeLabel(hwnd, L"Выбрано: 0", ID_LIBRARY_SELECTED, g_fontSmall);
        g_libraryStatus = makeUiControl(hwnd, WS_EX_TRANSPARENT, L"STATIC",
            L"НАШ КАТАЛОГ ИСТОЧНИКОВ\n\nLUCID CC0 v2: 1 169 792 тайла из примерно 33 000 исходных фото. Полный набор занимает около 158 ГБ и не вшит в EXE или GitHub.\n\nВыбери локальную папку датасета. Если внутри есть train, браузер откроет её автоматически.",
            SS_LEFT | SS_NOPREFIX, ID_LIBRARY_STATUS, g_fontSmall);

        (void)brand; (void)subtitle; (void)dataTitle; (void)dataHint;
        (void)trainTitle; (void)epochLabel; (void)patchLabel; (void)logTitle;
        (void)statusTitle; (void)statusHint; (void)openFolder; (void)syncTitle;
        (void)syncHint; (void)tokenLabel; (void)saveTokenButton; (void)tokenHelp;
        (void)libraryTitle; (void)libraryHint; (void)browseButton; (void)scanButton;
        (void)previousButton; (void)nextButton; (void)addButton;

        std::wstring candidate = defaultLibraryPath();
        if (!candidate.empty()) SetWindowTextW(g_libraryFolder, candidate.c_str());
        layoutTrainerControls(hwnd);
        setActivePage(TrainerPage::Training);
        appendLog(L"Репозиторий: brawlstarsssss4567-crypto/pulse-hud");
        appendLog(L"Ветка: pulse-black-hole-foundation");
        appendLog(L"База изображений хранится отдельно от EXE. Открой вкладку «Библиотека изображений».");
        return 0;
    }
    case WM_SIZE:
        layoutTrainerControls(hwnd);
        InvalidateRect(hwnd, nullptr, FALSE);
        return 0;
    case WM_GETMINMAXINFO: {
        auto* info = reinterpret_cast<MINMAXINFO*>(lParam);
        info->ptMinTrackSize.x = 1000;
        info->ptMinTrackSize.y = 760;
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        drawTrainerBackground(hdc, g_clientWidth, g_clientHeight);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case ID_TAB_TRAIN:
            setActivePage(TrainerPage::Training);
            return 0;
        case ID_TAB_LIBRARY:
            setActivePage(TrainerPage::Library);
            if (g_libraryFiles.empty() && !g_libraryScanning.load() && !controlText(g_libraryFolder).empty())
                scanLibrary();
            return 0;
        case ID_CHOOSE:
            chooseImages();
            return 0;
        case ID_START:
            startTraining();
            return 0;
        case ID_STOP:
            g_stopRequested = true;
            appendLog(L"Запрошена остановка. После текущего фрагмента будет сохранён результат.");
            return 0;
        case ID_OPEN_FOLDER:
            openRunFolder();
            return 0;
        case ID_SAVE_TOKEN: {
            std::wstring token = controlText(g_tokenEdit);
            if (saveToken(token)) {
                SetWindowTextW(g_tokenEdit, L"");
                SetWindowTextW(g_tokenStatus, L"Токен сохранён и зашифрован средствами Windows DPAPI.");
                appendLog(L"GitHub-токен сохранён в зашифрованном виде.");
                MessageBoxW(hwnd, L"Токен сохранён в зашифрованном виде для текущей учётной записи Windows.",
                    L"PULSE Local Trainer", MB_ICONINFORMATION);
            } else {
                MessageBoxW(hwnd, L"Не удалось сохранить токен. Проверь его формат и попробуй снова.",
                    L"PULSE Local Trainer", MB_ICONWARNING);
            }
            return 0;
        }
        case ID_TOKEN_HELP:
            ShellExecuteW(hwnd, L"open", L"https://github.com/settings/personal-access-tokens/new",
                nullptr, nullptr, SW_SHOWNORMAL);
            return 0;
        case ID_UPLOAD:
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case ID_LIBRARY_BROWSE:
            chooseLibraryFolder();
            return 0;
        case ID_LIBRARY_SCAN:
            scanLibrary();
            return 0;
        case ID_LIBRARY_ADD:
            addLibrarySelectionToTraining();
            return 0;
        case ID_LIBRARY_PREV:
            if (g_libraryPage > 0) { --g_libraryPage; populateLibraryPage(); }
            return 0;
        case ID_LIBRARY_NEXT: {
            size_t pages = (g_libraryFiles.size() + LIBRARY_PAGE_SIZE - 1) / LIBRARY_PAGE_SIZE;
            if (g_libraryPage + 1 < pages) { ++g_libraryPage; populateLibraryPage(); }
            return 0;
        }
        }
        break;
    case WM_NOTIFY: {
        auto* header = reinterpret_cast<NMHDR*>(lParam);
        if (header && header->hwndFrom == g_libraryList && header->code == LVN_ITEMCHANGED) {
            updateLibraryCounts();
            return 0;
        }
        break;
    }
    case WM_DRAWITEM:
        drawOwnerButton(reinterpret_cast<const DRAWITEMSTRUCT*>(lParam));
        return TRUE;
    case WM_CTLCOLOREDIT:
    case WM_CTLCOLORSTATIC:
        return onControlColor(reinterpret_cast<HWND>(lParam), reinterpret_cast<HDC>(wParam), msg);
    case WM_APP_LOG: {
        std::unique_ptr<std::wstring> p(reinterpret_cast<std::wstring*>(lParam));
        if (p) appendLog(*p);
        return 0;
    }
    case WM_APP_PROGRESS:
        g_progressValue = std::clamp(static_cast<int>(wParam), 0, 100);
        if (g_progressText) {
            std::wstring text = L"ВЫПОЛНЕНО · " + std::to_wstring(g_progressValue) + L"%";
            SetWindowTextW(g_progressText, text.c_str());
        }
        InvalidateRect(hwnd, nullptr, FALSE);
        return 0;
    case WM_APP_LIBRARY_DONE: {
        std::unique_ptr<std::vector<std::wstring>> files(
            reinterpret_cast<std::vector<std::wstring>*>(lParam));
        g_libraryScanning = false;
        if (g_libraryWorker.joinable()) g_libraryWorker.join();
        g_libraryFiles = files ? std::move(*files) : std::vector<std::wstring>{};
        g_libraryPage = 0;
        populateLibraryPage();
        std::wstring status = L"Сканирование завершено. Найдено локальных изображений: " +
            std::to_wstring(g_libraryFiles.size()) +
            L".\n\nПапки val, validation, test и benchmark исключены.";
        fs::path manifest = fs::path(g_libraryRoot) / L"lucid_ingestion.json";
        if (!fs::is_regular_file(manifest)) manifest = fs::path(g_libraryRoot).parent_path() / L"lucid_ingestion.json";
        if (fs::is_regular_file(manifest)) {
            std::string manifestText = readText(manifest);
            if (manifestText.find("Phips/lucid-cc0-v2") != std::string::npos &&
                manifestText.find("cc0-1.0") != std::string::npos)
                status += L"\n\nМанифест LUCID CC0 найден. Источник указан в локальных метаданных.";
            else
                status += L"\n\nМанифест найден, но источник и лицензия не подтверждены этим тренером.";
        } else {
            status += L"\n\nМанифест LUCID не найден. Для пользовательской папки происхождение и лицензия изображений отдельно не проверены.";
        }
        if (g_libraryFiles.size() >= LIBRARY_SCAN_LIMIT)
            status += L"\n\nПоказ первых 10 000 найденных файлов. Остальная часть большого набора не индексируется в этой лёгкой версии.";
        if (g_libraryFiles.empty())
            status = L"Подходящие изображения не найдены.\nПроверь папку train и наличие JPG/PNG/BMP/TIFF.";
        SetWindowTextW(g_libraryStatus, status.c_str());
        appendLog(L"Библиотека просканирована: " + std::to_wstring(g_libraryFiles.size()) + L" изображений.");
        return 0;
    }
    case WM_APP_DONE:
        if (g_worker.joinable()) g_worker.join();
        setTrainingUi(false);
        SetWindowTextW(g_progressText, wParam ? L"ОСТАНОВЛЕНО · РЕЗУЛЬТАТ СОХРАНЁН" : L"ЗАВЕРШЕНО · 100%");
        g_progressValue = 100;
        InvalidateRect(hwnd, nullptr, FALSE);
        appendLog(wParam ? L"Обучение остановлено. Промежуточные результаты сохранены."
                         : L"Цикл обучения завершён.");
        return 0;
    case WM_CLOSE:
        if (g_training) {
            g_stopRequested = true;
            if (g_worker.joinable()) g_worker.join();
        }
        if (g_libraryScanning.load()) {
            g_libraryCancel = true;
            if (g_libraryWorker.joinable()) g_libraryWorker.join();
        }
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        if (g_backgroundBrush) { DeleteObject(g_backgroundBrush); g_backgroundBrush = nullptr; }
        if (g_editBrush) { DeleteObject(g_editBrush); g_editBrush = nullptr; }
        if (g_libraryImages) { ImageList_Destroy(g_libraryImages); g_libraryImages = nullptr; }
        if (g_fontBody) { DeleteObject(g_fontBody); g_fontBody = nullptr; }
        if (g_fontSmall) { DeleteObject(g_fontSmall); g_fontSmall = nullptr; }
        if (g_fontHeading) { DeleteObject(g_fontHeading); g_fontHeading = nullptr; }
        if (g_fontBrand) { DeleteObject(g_fontBrand); g_fontBrand = nullptr; }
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
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.hbrBackground = nullptr;
    wc.lpszClassName = CLASS_NAME;
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return 1;
    HWND hwnd = CreateWindowExW(0, CLASS_NAME, L"PULSE Local Trainer",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT, 1080, 800, nullptr, nullptr, instance, nullptr);
    if (!hwnd) {
        GdiplusShutdown(g_gdiplusToken);
        return 1;
    }
    ShowWindow(hwnd, show == SW_HIDE ? SW_SHOWNORMAL : show);
    UpdateWindow(hwnd);
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    GdiplusShutdown(g_gdiplusToken);
    return static_cast<int>(msg.wParam);
}
