/*
 * Copyright (c) 2026:  G-CSC, Goethe University Frankfurt
 *
 * This file is part of UG4.
 *
 * UG4 is free software: you can redistribute it and/or modify it under the
 * terms of the GNU Lesser General Public License version 3 (as published by the
 * Free Software Foundation) with the following additional attribution
 * requirements (according to LGPL/GPL v3 §7):
 *
 * (1) The following notice must be displayed in the Appropriate Legal Notices
 * of covered and combined works: "Based on UG4 (www.ug4.org/license)".
 *
 * (2) The following notice must be displayed at a prominent place in the
 * terminal output of covered works: "Based on UG4 (www.ug4.org/license)".
 *
 * (3) The following bibliography is recommended for citation and must be
 * preserved in all covered files:
 * "Reiter, S., Vogel, A., Heppner, I., Rupp, M., Nägel, A., and Wittum, G. UG4 --
 *   a novel flexible software system for simulating pde based models on high
 *   performance computers. Computing and visualization in science 16, 4 (2013),
 *   165-179"
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU Lesser General Public License for more details.
 */

#ifndef __H__UG__CPU_ALGEBRA__OPENMP_THREAD_CONFIG__
#define __H__UG__CPU_ALGEBRA__OPENMP_THREAD_CONFIG__

#ifdef UG_OPENMP
#include <omp.h>
#endif

namespace ug {

inline int& OpenMPThreadCountSetting()
{
	static int numThreads = 0;
	return numThreads;
}

inline void SetOpenMPThreadCount(int numThreads)
{
	OpenMPThreadCountSetting() = numThreads;
}

inline int GetOpenMPThreadCount()
{
#ifdef UG_OPENMP
	const int numThreads = OpenMPThreadCountSetting();
	return numThreads == 0 ? omp_get_max_threads() : numThreads;
#else
	return 1;
#endif
}

} // namespace ug

#endif
