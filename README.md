# Databoard Core

The databoard project develops tools and workflows for
working with machine learning models such as LLMs and parsers.

## Folder structure

Don't be frightened by the deeply nested folder structure.
It follows the standard Python package structure and
makes the core classes available to the databoard server and to your local scripts.

The core repository is a Python package:

- src/databoard_core/clients contains the client classes to interact with LLMs and parsers.
- src/databoard_core/flow contains the workflow classes that provide wrappers to feed data into
  an LLM and convert the output to the desired target format.
- src/databoard_core/resources/prompts contains the default prompting templates to generate LLM prompts.
- src/databoard_core/utils contains utility functions.

## Branches

The main branch contains a slim version without local models.
For deploying the databoard server, use the main branch.

The localmodels branch contains clients for running local models (e.g. ollama).
Thus, it requires CUDA and other large dependencies.
We are planning to split local model clients into a separate repository.

## Installation

For local development, you create a `databoard` working directory
and clone the `databoard_core` repository into this directory as a subfolder.

Then you create a Python venv within the working directory
and install the core repository as a Python module in edit mode.
This makes the core classes available to your local scripts.

```
pip install -e ./databoard_core
pip install -r ./databoard_core/requirements.txt
```

Copy the .env.default file to .env and set the environment variables as needed.

## Usage

After installing the package, see the `examples` folder for example scripts that use the core classes.

- examples/workflows: Use the datavana workflow classes to feed data into an LLM, with pre- and processing steps.
  The parse.py example uses the ParseWorkflow to parse texts into XML, without an LLM.
- examples/clients: Direct API requests to LLMs.
- examples/embeddings: Use Qdrant to generate and query vector representations of text data (experimental).

# Base components

The `BaseWorkflow()` class implements the following input-output-functions
making your life easy:

- dataToData: String input, string output.
- csvToFiles: CSV input, output is stored in single text files for each case.
- filesToCsv: One text file for each case, CSV output.
- csvToCsv: From a csv table to a csv table.
- filesToFiles: From a folder with input files to a folder with output files.

Four different workflows are derived from the base class:  

- CodingWorkflow: The workflow is used for content analysis if you have predefined categories.
  You provide a codebook with category name, description, and optionally examples.  
  The LLM workflow will output one or multiple matching categories.
- SummaryWorkflow: The workflow is used for qualitative content analysis approaches.
  The input is condensed into a shorter summary, phrase or keyword.
  If you provide categories, one summary or keyword is provided for each category.
  This workflow is very open. You can use it to bypass pre- and postprocessing and
  work with raw LLM results.
- AnnoWorkflow: The workflow can be used to find text segments, for example for annotating
  named entities. According to a rule set, the matching text segments are enclosed in tags.
- TripleWorkflow: The workflow is used for extracting statements from the inputs.  
  Each statement consists of a subject-predicate-object triple. Such a structure
  is, for example, used for knowledge graphs (RDF).
  
Two types of LLM interfaces are implemented:

- Ollama: You can use a locally running Ollama docker container (in the localmodels branch).
- Llm: You can use the UniGPT provided models. The interface is in principle compatible
  with other LLM providers such as OpenAI APIs.

The workflow functions support the following settings:

Optional settings:

- inputCol Name of the column in the input data containing the text to process. Defaults to 'text'.
           Either set inputCol or fileCol to a string value and the other to None.
- fileCol Name of the column in the input data containing a file name to load. Defaults to None.
          Either set inputCol or fileCol to a string value and the other to None.
- outputCol Name of the column to store the result. Defaults to 'db_result'.
- outputFolder Name of the folder where the result text should be stored or None.
               If None, no files will be generated.
               Defaults to None.
- statusCol Name of the column to log errors. Defaults to 'db_status'.
- promptFolder Folder that contains the prompt files. Defaults to 'prompts/default'.
               Set to False if you provide the prompts as text
               in the systemPrompt and userPrompt parameters.
- systemPrompt: A file name to the system prompt file. Defaults to 'coding_system.txt'.
                If promptFolder is False, the prompt text.
- userPrompt: A file name to the user prompt file. Defaults to 'coding_user.txt'.
              To feed the text into the model without a prompt file, set userPrompt to False.
              If promptFolder is False, provide the prompt text.
- useCache: Whether to load answers from the cache if they already were retrieved early.
            A cache entry is identified by a hash generated from
            the LLM configuration (server name, model name), the system prompt and the user prompt.
            Possible values are:
            False for skipping the cache.
            True for querying the LLM if no cache entry exits.
            'Only' for only processing values that are in the cache, without any new queries to the LLM.
- rawAnswer: Whether to return the answer message or all raw values of the model response.
- model: The model name to use. Defaults to the model defined in the LLM client.
- temperature: The temperature to use. Defaults to the temperature defined in the LLM client.

# Parsing

The `ParseWorkflow()` class parses texts that are written in a specific notation and returns XML. The model setting selects the parser.

```
wf = ParseWorkflow(model='dio')
results = wf.dataToData(['text one', 'text two'])
```

Settings:

- model: The parser model, for example `dio`. Pass it to the constructor as above,
  or in the call settings as `{'model': 'dio'}`. Call settings override constructor
  settings. There is no default. A missing model, a non-string model, or an invalid
  model name raise a `ValueError`.

The input is a string or a list of strings.
The workflow returns one result per input, in the order of the input.

Each input always runs through the transform of the dialect:

1. Preprocessing: The raw text is unified by the preprocessing rules of the dialect,
   for example look-alike characters or broken markup are replaced.
   A leading BOM and surrounding whitespace are removed.
2. Parsing with the parser settings of the dialect.
3. Serialization as slim XML: Plain text is not wrapped in extra elements, lines are kept inline.

Each result is a dict with the following keys:

- db_result: The parsed text as XML. If errors occurred, this may be a partial tree or None.
- db_status: A summary of the failing errors (level, position and message), or None if none.
  Notices and warnings do not fail an input.

## Available parsers

A parser model maps to a transform module named after it:

| Model | Description                            |
|-------|----------------------------------------|
| dio   | Die Deutschen Inschriften Online (DIO) |

Use `ParserClient.hasModel(model)` from `databoard_core.clients` to check whether a model is available.

## Adding a new dialect

1. Create a folder for the dialect in `src/databoard_core/resources/parser`, for example `mydialect`.
   It contains at least four files, see the `dio` folder for an example:

   | File                    | Content                                                 |
   |-------------------------|---------------------------------------------------------|
   | `mydialect.ebnf`        | The grammar                                             |
   | `mydialectParser.py`    | The parser generated from the grammar with DHParser     |
   | `mydialectConfig.ini`   | The DHParser settings of the parser                     |
   | `transform.py`          | The `Transform` class: preprocessing, parsing and serialization |

   Further files used by the transform go into the same folder,
   for example the preprocessing rules `preprocess.csv` of the dialect.

2. Add fixtures in `tests/fixtures/mydialect` and test the transform through `ParseWorkflow`,see
   `tests/test_dio_transform.py`.

To create a new parser for a dialect, you first create an ebnf file.
The following command, to be executed in the dialect folder, generates the parser and the config file:

```
dhparser mydialect.ebnf
```

# Image detection

The `ImageWorkflow()` class runs image detection with a model such as YOLO and
returns the detected shapes.

```
wf = ImageWorkflow()
results = wf.dataToData(['image1.jpg', 'image2.jpg'])
```

Settings:

- model: The detection model, defaults to `lucia`. It resolves to the file
  `<model>.onnx` in the model folder, for example `lucia.onnx`.
- names: The class names used for labeling, defaults to `['line']`.

Each result is a dict with the following keys:

- db_result: A JSON string of the detected shapes. Each shape is a dict with
  the keys `bbox` (a `[x1, y1, x2, y2]` bounding box), `score`, `label` and
  `polygon` (the mask polygon, or None if the model does not segment).
- db_status: A summary of the error, or None if none.

## Models

Models are not part of the repository. Place an `.onnx` file in
`src/databoard_core/resources/models/` (gitignored), and override the folder
with the `DATABOARD_MODEL_FOLDER` environment variable on the server. See
`src/databoard_core/resources/models/README.md`.

Image detection runs with ONNX Runtime, without torch or ultralytics:

```
pip install onnxruntime opencv-python-headless
```
