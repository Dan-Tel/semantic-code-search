"""Extract named functions using the original Tree-sitter TS/TSX grammar."""
from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_typescript as grammar
from .source_files import find_source_files

PARSERS={False:Parser(Language(grammar.language_typescript())), True:Parser(Language(grammar.language_tsx()))}


def find_nodes_by_type(root,target_type):
    result=[]; stack=[root]
    while stack:
        node=stack.pop()
        if node.type==target_type: result.append(node)
        stack.extend(reversed(node.named_children))
    return result


def get_node_text(node,source): return source[node.start_byte:node.end_byte].decode('utf-8',errors='replace')


def extract_functions(path):
    path=Path(path); source=path.read_bytes(); tree=PARSERS[path.suffix.lower() in ('.tsx','.jsx')].parse(source)
    records=[]
    for kind in ('function_declaration','generator_function_declaration','method_definition','variable_declarator'):
        for node in find_nodes_by_type(tree.root_node,kind):
            name=node.child_by_field_name('name')
            if name is None: continue
            if kind=='variable_declarator':
                value=node.child_by_field_name('value')
                if value is None or value.type not in ('arrow_function','function_expression','generator_function'): continue
                label=value.type
            else: label=kind
            records.append(dict(path=str(path),name=get_node_text(name,source),kind=label,start_line=node.start_point[0]+1,
                                end_line=node.end_point[0]+1,code=get_node_text(node,source)))
    return sorted(records,key=lambda p:p['start_line'])


def extract_repository_functions(repository_path):
    return [p for path in find_source_files(repository_path) for p in extract_functions(path)]
