#!/usr/bin/env python3
"""
Command-line interface for Smart QA Library.
"""
import argparse
import sys
import json
from pathlib import Path
from typing import Optional

from smart_qa import LLMClient


def read_file(filepath: str) -> str:
    """Read text from file."""
    try:
        return Path(filepath).read_text(encoding='utf-8')
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except IOError as e:
        print(f"Error reading file: {e}")
        sys.exit(1)


def save_output(output: str, filepath: str) -> None:
    """Save output to file."""
    try:
        Path(filepath).write_text(output, encoding='utf-8')
        print(f"Output saved to: {filepath}")
    except IOError as e:
        print(f"Error saving output: {e}")
        sys.exit(1)


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Smart QA Tool - Intelligent document processing with Gemini API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --file document.txt summarize
  %(prog)s --file context.txt ask "What is the main topic?"
  %(prog)s --file document.txt extract --save entities.json
  %(prog)s --clear-cache
        """
    )
    
    # Input source arguments
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--file", "-f",
        help="Load text from a file"
    )
    input_group.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear all cached results"
    )
    
    # Command arguments
    parser.add_argument(
        "command",
        choices=["summarize", "ask", "extract"],
        nargs="?",
        help="Command to execute"
    )
    
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask (required for 'ask' command)"
    )
    
    # Output arguments
    parser.add_argument(
        "--save", "-s",
        help="Save output to a file"
    )
    
    parser.add_argument(
        "--model", "-m",
        default="gemini-pro",
        help="Model to use (default: gemini-pro)"
    )
    
    args = parser.parse_args()
    
    # Handle clear-cache command
    if args.clear_cache:
        try:
            client = LLMClient()
            client.clear_cache()
            print("Cache cleared successfully.")
        except Exception as e:
            print(f"Error clearing cache: {e}")
            sys.exit(1)
        return
    
    # Validate command is provided when using file input
    if not args.command:
        parser.error("command is required when using --file")
    
    # Validate question for ask command
    if args.command == "ask" and not args.question:
        parser.error("question is required for 'ask' command")
    
    try:
        # Read input file
        text = read_file(args.file)
        
        # Initialize client
        client = LLMClient(model_name=args.model)
        
        # Execute command
        if args.command == "summarize":
            print("Generating summary...")
            result = client.summarize(text)
            print("\n" + "="*50)
            print("SUMMARY:")
            print("="*50)
            print(result)
        
        elif args.command == "ask":
            print(f"Answering question: {args.question}")
            result = client.ask(text, args.question)
            print("\n" + "="*50)
            print("ANSWER:")
            print("="*50)
            print(result)
        
        elif args.command == "extract":
            print("Extracting entities...")
            result = client.extract_entities(text)
            print("\n" + "="*50)
            print("ENTITIES:")
            print("="*50)
            
            # Pretty print JSON
            formatted_result = json.dumps(result, indent=2, ensure_ascii=False)
            print(formatted_result)
            
            # For JSON output, use the formatted version
            result_output = formatted_result
        
        # Save output if requested
        if args.save:
            if args.command == "extract":
                save_output(json.dumps(result, indent=2, ensure_ascii=False), args.save)
            else:
                save_output(result, args.save)
    
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()