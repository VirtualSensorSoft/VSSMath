file(READ "${HEADER}" header)
string(REGEX REPLACE "[ \t\r\n]+" " " header "${header}")
string(REPLACE "/// " "" header "${header}")
string(FIND "${header}"
  "Successful local propagation makes no assertion about the existence of unconditional ratio moments."
  claim)
if(claim EQUAL -1)
  message(FATAL_ERROR "The public ratio propagation header must state its moment claim boundary")
endif()
