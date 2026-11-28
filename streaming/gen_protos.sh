#!/bin/sh
# Regenerate Python stubs from proto/ into streaming/gen/.
# Use grpcio-tools==1.68.1 (pinned in streaming/requirements-*.txt): the generated
# code must import under the pinned protobuf 5.x runtime.
set -eu
cd "$(dirname "$0")/.."
rm -rf streaming/gen/sentinel
python -m grpc_tools.protoc -I proto \
    --python_out=streaming/gen --pyi_out=streaming/gen --grpc_python_out=streaming/gen \
    proto/sentinel/v1/inference.proto proto/sentinel/v1/ingest.proto
touch streaming/gen/sentinel/__init__.py streaming/gen/sentinel/v1/__init__.py
echo "generated: $(find streaming/gen/sentinel -name '*.py*' | sort | tr '\n' ' ')"
