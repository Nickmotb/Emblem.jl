using Documenter
using EMBLEM

DocMeta.setdocmeta!(EMBLEM, :DocTestSetup, :(using EMBLEM); recursive = true)

makedocs(;
    modules  = [EMBLEM],
    authors  = "Nickolas Moccetti Bardi",
    sitename = "EMBLEM.jl",
    format   = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        edit_link  = "main",
    ),
    pages    = [
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo      = "github.com/Nickmotb/EMBLEM.git",
    devbranch = "main",
)
