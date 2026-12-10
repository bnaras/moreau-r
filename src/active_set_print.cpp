// Where the progress text of the active-set solver goes.
//
// The solver in active_set/ hands its verbose output to moreau_as_print()
// and leaves the definition of that function to the program that embeds
// it. In an R package the text belongs on the R console, so that sink() and
// capture.output() see it.

#include <R_ext/Print.h>

#include "moreau/active_set_c_api.h"

extern "C" void moreau_as_print(const char* text) {
    Rprintf("%s", text);
}
