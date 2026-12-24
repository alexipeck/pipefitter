use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{
    Expr, Ident, Result, Token, Type, Visibility, braced,
    parse_macro_input,
};

// ---------------------------------------------------------------------------
// describe!
// ---------------------------------------------------------------------------

struct DescribeStage {
    name: Ident,
    input: Type,
    output: Type,
}

struct DescribeInput {
    attrs: Vec<syn::Attribute>,
    vis: Visibility,
    name: Ident,
    error: Option<Type>,
    stages: Vec<DescribeStage>,
    ordered: Option<Ident>,
    in_flight: Option<Expr>,
    profile: Option<Expr>,
    batching: Option<Expr>,
    backlog_limit: Option<Expr>,
}

impl Parse for DescribeInput {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let attrs = input.call(syn::Attribute::parse_outer)?;
        let vis = input.parse()?;
        input.parse::<Token![struct]>()?;
        let name: Ident = input.parse()?;
        let content;
        braced!(content in input);
        if !input.is_empty() {
            return Err(input.error("`describe!` takes one `struct Name { .. }`"));
        }

        let mut error = None;
        let mut stages: Vec<DescribeStage> = Vec::new();
        let mut ordered = None;
        let mut in_flight = None;
        let mut profile = None;
        let mut batching = None;
        let mut backlog_limit = None;
        let duplicate = |ident: &Ident| {
            syn::Error::new(ident.span(), format!("`{ident}` is given twice"))
        };

        while !content.is_empty() {
            // `type Error = T;`
            if content.peek(Token![type]) {
                content.parse::<Token![type]>()?;
                let key: Ident = content.parse()?;
                if key != "Error" {
                    return Err(syn::Error::new(
                        key.span(),
                        "expected `type Error = ..;` (the input and output types come from the stages)",
                    ));
                }
                content.parse::<Token![=]>()?;
                let value: Type = content.parse()?;
                content.parse::<Token![;]>()?;
                if error.replace(value).is_some() {
                    return Err(duplicate(&key));
                }
                continue;
            }

            let key: Ident = content.parse()?;
            if content.peek(Token![:]) {
                // A stage: `name: Input => Output,`
                content.parse::<Token![:]>()?;
                let stage_input: Type = content.parse()?;
                content.parse::<Token![=>]>()?;
                let stage_output: Type = content.parse()?;
                if !content.is_empty() {
                    content.parse::<Token![,]>()?;
                }
                if stages.iter().any(|stage| stage.name == key) {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("two stages are named `{key}`"),
                    ));
                }
                if ordered.is_some() || in_flight.is_some() || profile.is_some() || batching.is_some() || backlog_limit.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "stages come before `ordered`, `in_flight`, `profile`, `batching` and `backlog_limit`",
                    ));
                }
                stages.push(DescribeStage {
                    name: key,
                    input: stage_input,
                    output: stage_output,
                });
                continue;
            }
            match key.to_string().as_str() {
                "ordered" => {
                    content.parse::<Token![;]>()?;
                    if ordered.is_some() {
                        return Err(duplicate(&key));
                    }
                    ordered = Some(key);
                }
                "in_flight" => {
                    content.parse::<Token![=]>()?;
                    let value: Expr = content.parse()?;
                    content.parse::<Token![;]>()?;
                    if in_flight.replace(value).is_some() {
                        return Err(duplicate(&key));
                    }
                }
                "profile" => {
                    content.parse::<Token![=]>()?;
                    let value: Expr = content.parse()?;
                    content.parse::<Token![;]>()?;
                    if profile.replace(value).is_some() {
                        return Err(duplicate(&key));
                    }
                }
                "batching" => {
                    content.parse::<Token![=]>()?;
                    let value: Expr = content.parse()?;
                    content.parse::<Token![;]>()?;
                    if batching.replace(value).is_some() {
                        return Err(duplicate(&key));
                    }
                }
                "backlog_limit" => {
                    content.parse::<Token![=]>()?;
                    let value: Expr = content.parse()?;
                    content.parse::<Token![;]>()?;
                    if backlog_limit.replace(value).is_some() {
                        return Err(duplicate(&key));
                    }
                }
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        "expected a stage (`name: Input => Output,`), `type Error = ..;`, \
                         `ordered;`, `in_flight = ..;`, `profile = ..;`, `batching = ..;` \
                         or `backlog_limit = ..;`",
                    ));
                }
            }
        }

        if stages.is_empty() {
            return Err(syn::Error::new(
                name.span(),
                "a described pipeline needs at least one stage: `name: Input => Output,`",
            ));
        }
        Ok(DescribeInput {
            attrs,
            vis,
            name,
            error,
            stages,
            ordered,
            in_flight,
            profile,
            batching,
            backlog_limit,
        })
    }
}

/// Declares a pipeline as a chain of named stages with their types, and what
/// is wanted from running it. See `piper::describe!` for the full
/// documentation.
#[proc_macro]
pub fn describe(input: TokenStream) -> TokenStream {
    let DescribeInput {
        attrs,
        vis,
        name,
        error,
        stages,
        ordered,
        in_flight,
        profile,
        batching,
        backlog_limit,
    } = parse_macro_input!(input as DescribeInput);

    let error = error.unwrap_or_else(|| syn::parse_quote!(::std::string::String));
    let pipeline_input = stages[0].input.clone();
    let pipeline_output = stages[stages.len() - 1].output.clone();

    // One type parameter per stage, named so that it cannot shadow a type
    // the stage types mention.
    let params: Vec<Ident> = stages
        .iter()
        .map(|stage| format_ident!("Stage_{}", stage.name))
        .collect();
    let fields = stages.iter().zip(&params).map(|(stage, param)| {
        let field = &stage.name;
        let doc = format!(
            "The `{field}` stage: anything `PipelineGraphBuilder::add_node` takes, from `{}` to `{}`.",
            type_text(&stage.input),
            type_text(&stage.output)
        );
        quote! {
            #[doc = #doc]
            pub #field: #param
        }
    });
    let bounds = stages.iter().zip(&params).map(|(stage, param)| {
        let (input, output) = (&stage.input, &stage.output);
        quote! {
            #param: ::piper::IntoNodeSpec<#error, Input = #input, Output = #output>
        }
    });
    let bounds: Vec<_> = bounds.collect();
    // Each parameter defaults to the stage as a `NodeSpec`, which is what
    // `node(..)`, `map_stage(..)` and the like return. So the bare struct
    // name is a complete type wherever a type has to be written (a function
    // that builds the pipeline, a field that holds it).
    let params_with_defaults = stages.iter().zip(&params).map(|(stage, param)| {
        let (input, output) = (&stage.input, &stage.output);
        quote! {
            #param = ::piper::NodeSpec<#input, #output, #error>
        }
    });
    let add_stages = stages.iter().map(|stage| {
        let field = &stage.name;
        let text = field.to_string();
        quote! {
            .stage(::piper::IntoNodeSpec::into_node_spec(self.#field).named(#text))
        }
    });
    // Each stage must take what the stage before it gives. Written so that a
    // mismatch is reported at the later stage's input type.
    let link_checks = stages.windows(2).map(|pair| {
        let gives = &pair[0].output;
        let takes = &pair[1].input;
        quote::quote_spanned! { syn::spanned::Spanned::span(takes) =>
            let _: ::std::marker::PhantomData<#gives> = ::std::marker::PhantomData::<#takes>;
        }
    });
    let ordered = ordered.map(|_| quote! { .ordered() });
    let in_flight = in_flight.map(|value| quote! { .in_flight(#value) });
    let profile = profile.map(|value| quote! { .profile(#value) });
    let batching = batching.map(|value| quote! { .batching(#value) });
    let backlog_limit = backlog_limit.map(|value| quote! { .backlog_limit(#value) });

    let chain: Vec<String> = std::iter::once(type_text(&pipeline_input))
        .chain(
            stages
                .iter()
                .flat_map(|stage| [format!("`{}`", stage.name), type_text(&stage.output)]),
        )
        .collect();
    let shape_doc = format!("Stages: {}.", chain.join(" → "));

    quote! {
        #(#attrs)*
        #[doc = ""]
        #[doc = #shape_doc]
        #[doc = "Generated by `piper::describe!`. Give every field its stage, then call `run`, `start` or `train`, or `describe` for the `Description` to set more on."]
        #[allow(non_camel_case_types)]
        #vis struct #name<#(#params_with_defaults),*> {
            #(#fields,)*
        }

        #[allow(non_camel_case_types)]
        impl<#(#params),*> #name<#(#params),*>
        where
            #(#bounds,)*
        {
            /// The pipeline as a `piper::Description`: its stages in order,
            /// each named after its field, with what the declaration asks
            /// for already set. Use it to set what is only known at run time
            /// (`in_flight`, `profile`, `batching`, `backlog_limit`, `config`, budgets through
            /// `builder`).
            pub fn describe(self) -> ::piper::Description<#pipeline_input, #pipeline_output, #error> {
                #(#link_checks)*
                ::piper::describe::<#pipeline_input, #error>()
                    #(#add_stages)*
                    #ordered
                    #in_flight
                    #profile
                    #batching
                    #backlog_limit
            }

            /// Starts the pipeline: `piper::Description::start`.
            #[allow(clippy::type_complexity)]
            pub fn start(
                self,
            ) -> ::piper::Result<
                (
                    ::piper::Feed<#pipeline_input>,
                    ::piper::Outputs<#pipeline_output>,
                    ::piper::Run<#pipeline_input, #pipeline_output, #error>,
                ),
                #error,
            > {
                self.describe().start()
            }

            /// Runs a finite batch and returns its outputs:
            /// `piper::Description::run`.
            pub fn run<__PiperInputs>(
                self,
                inputs: __PiperInputs,
            ) -> ::piper::Result<::std::vec::Vec<#pipeline_output>, #error>
            where
                __PiperInputs: ::std::iter::IntoIterator<Item = #pipeline_input>,
            {
                self.describe().run(inputs)
            }

            /// A training run on a sample of the input, returning the profile
            /// it measured: `piper::Description::train`.
            pub fn train<__PiperInputs>(
                self,
                sample: __PiperInputs,
            ) -> ::piper::Result<::piper::Profile, #error>
            where
                __PiperInputs: ::std::iter::IntoIterator<Item = #pipeline_input>,
            {
                self.describe().train(sample)
            }
        }
    }
    .into()
}

/// A type as it would be written, for generated documentation.
fn type_text(ty: &Type) -> String {
    quote!(#ty)
        .to_string()
        .replace(" :: ", "::")
        .replace(" < ", "<")
        .replace(" >", ">")
        .replace("< ", "<")
        .replace(" ,", ",")
        .replace("& ", "&")
}
