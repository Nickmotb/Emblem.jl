# Builds the documentation:  julia --project=docs docs/make.jl   (output in docs/build; deploys only on CI)
using Documenter, DocumenterMermaid
using Emblem

makedocs(;
    modules   = [Emblem],
    authors   = "Nickolas Moccetti Bardi",
    sitename  = "Emblem.jl",
    format    = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        edit_link  = "main",
        assets     = String[],
    ),
    checkdocs = :exports,
    doctest   = false,                      # examples need table sets (gen/), which CI does not have
    pages     = [
        "Introduction"           => "index.md",
        "Mathematical framework" => "framework.md",
        "Getting started"        => "getting_started.md",
        "Source types"           => "sources.md",
        "Parallelization"        => "parallel.md",
    ],
)

deploydocs(;
    repo      = "github.com/Nickmotb/Emblem.jl.git",
    devbranch = "main",
)
