using Documenter
using Emblem

DocMeta.setdocmeta!(Emblem, :DocTestSetup, :(using Emblem); recursive = true)

makedocs(;
    modules  = [Emblem],
    authors  = "Nickolas Moccetti Bardi",
    sitename = "Emblem.jl",
    format   = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        edit_link  = "main",
    ),
    pages    = [
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo      = "github.com/Nickmotb/Emblem.jl.git",
    devbranch = "main",
)
