/* OralInsight.exe: starts runtime\pythonw.exe app\launcher.py from the folder this file lies in. */
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE a, HINSTANCE b, PWSTR args, int show) {
    static wchar_t folder[32768], python[32768], line[32768];
    GetModuleFileNameW(NULL, folder, 32767);
    wchar_t *end = wcsrchr(folder, L'\\');
    if (end) *end = 0;
    swprintf(python, 32768, L"%ls\\runtime\\pythonw.exe", folder);
    if (GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(NULL, L"The other files of Oral Insight are not here.\n\n"
                    L"Please extract the whole ZIP file first (right-click it, then \"Extract All\"), "
                    L"then start OralInsight.exe from the extracted folder.", L"Oral Insight", MB_ICONINFORMATION);
        return 1;
    }
    swprintf(line, 32768, L"\"%ls\" -E -s \"%ls\\app\\launcher.py\" %ls", python, folder, args ? args : L"");
    STARTUPINFOW start = { sizeof start };
    PROCESS_INFORMATION process;
    if (!CreateProcessW(python, line, NULL, NULL, FALSE, 0, NULL, folder, &start, &process)) {
        MessageBoxW(NULL, L"Windows did not allow Oral Insight to start. An antivirus program may have blocked it.",
                    L"Oral Insight", MB_ICONERROR);
        return 1;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
