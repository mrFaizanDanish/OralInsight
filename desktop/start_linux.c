/* OralInsight for Linux: starts runtime/bin/python3 app/launcher.py from the folder this file lies in.
   A small program instead of a script, because file managers run a program on double-click but open a script as text. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int count, char **given) {
    static char folder[4096], python[4200], launcher[4200];
    ssize_t size = readlink("/proc/self/exe", folder, sizeof folder - 1);
    if (size < 0) return 1;
    folder[size] = 0;
    *strrchr(folder, '/') = 0;
    snprintf(python, sizeof python, "%s/runtime/bin/python3", folder);
    snprintf(launcher, sizeof launcher, "%s/app/launcher.py", folder);
    char **args = calloc(count + 4, sizeof *args);
    int n = 0;
    args[n++] = python; args[n++] = "-E"; args[n++] = "-s"; args[n++] = launcher;
    for (int i = 1; i < count; i++) args[n++] = given[i];
    execv(python, args);
    fprintf(stderr, "Oral Insight: the folder is not complete (%s is missing).\n", python);
    return 1;
}
