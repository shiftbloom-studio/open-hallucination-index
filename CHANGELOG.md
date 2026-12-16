# Changelog

All notable changes to this project are listed here.

## 2.2.1 - 2026-12-17

### Security
- Reliability and security findings from SonarQube resolved.

### Changed
- Relicensed under the MIT License.
- The API moves to Python 3.15; frontend, worker, MCP server and their dependencies are updated to their latest versions, including agents 0.37 and Babel 8.1.8.
- The MCP source adapters share one client guard and one word-stripping helper.

### Fixed
- The API type-checks cleanly again under the current numpy stubs.
