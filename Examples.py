# -*- coding: utf-8 -*-
"""
Created on Mon May 26 12:09:24 2025

@author: sieben01
"""

from SNOMSpectroscopyData import NanoFTIRData, apodization_function_handler, THzTDSData
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy 
filepath = "data/2025-04-07 110534 Interferograms AuEvaporatedSubstrate_79nmTA_100mA.txt"


""" Source correction examples [note: not using the correct values for the given measurement, but are only meant for illustration] """
# x = np.linspace(0,1,100)
# test = NanoFTIRData().read(filepath)
# data  = test.applySourceCorrection("data/RC_256.dat")
# fig, ax = plt.subplots(1,1)
# ax.plot(x,test.source(x),color="black")
# ax.set_xlabel("Time t / T")
# ax.set_ylabel("Source strength / a.u.")
# ax.set_title("File-loaded correction")

# test = NanoFTIRData().read(filepath)
# data  = test.applySourceCorrection(1)
# fig, ax = plt.subplots(1,1)
# ax.plot(x,test.source(x),color="black")
# ax.set_xlabel("Time t / T")
# ax.set_ylabel("Source strength / a.u.")
# ax.set_title("Constant correction")

# test = NanoFTIRData().read(filepath)
# data  = test.applySourceCorrection([10,2,1])
# fig, ax = plt.subplots(2,1,figsize=(8,11))
# ax[0].plot(x,test.source(x),color="black")
# ax[0].set_xlabel("Time t / T")
# ax[0].set_ylabel("Source strength / a.u.")
# ax[0].set_title("Array-based correction")
# ax[1].plot(test.M_even*1E6,np.real(test.interferograms[2][0,:]),color="blue",label="Correction factor 10")
# ax[1].plot(test.M_even*1E6,np.real(test.interferograms[2][14,:]),color="red",label="Correction factor 1")
# ax[1].set_xlabel("Mirror displacement / µm")
# ax[1].set_ylabel("Second order interferogram (real part) / a.u.")



""" Complex rotation example - Comparison "indiv" and "all" fitting """
# test = NanoFTIRData().read(filepath)
# test2 = deepcopy(test)

# fig, ax = plt.subplots(1,1)
# fig2, ax2 = plt.subplots(1,1)
# order = 2
# ax.scatter(np.real(test.interferograms[order]).flatten(),np.imag(test.interferograms[order]).flatten(),label="Before Rotation")
# ax2.scatter(np.real(test2.interferograms[order]).flatten(),np.imag(test2.interferograms[order]).flatten(),label="Before Rotation")

# test.applyComplexRotation("all") #"fit indiv
# test2.applyComplexRotation("indiv") #"fit indiv

# ax.scatter(np.real(test.interferograms[order]).flatten(),np.imag(test.interferograms[order]).flatten(),label="After Rotation")
# ax2.scatter(np.real(test2.interferograms[order]).flatten(),np.imag(test2.interferograms[order]).flatten(),label="After Rotation")
# ax.legend()
# ax2.legend()

# ax.set_title("Rotation - all")
# ax2.set_title("Rotation - indiv")

# for axis in [ax,ax2]:
#     axis.set_xlabel("Real part / a.u.")
#     axis.set_ylabel("Imaginary part / a.u.")



""" Average shift example """
# test = NanoFTIRData().read(filepath)
# fig, ax = plt.subplots(1,1)
# ax.plot(test.M_even*1E6, np.real(test.interferograms[2][4,:]),color="black",label="Original")
# test2 = deepcopy(test)
# test.applyAverageShift(mode="all")
# delim_indices = [0,350]
# test2.applyAverageShift(mode="all",delims=delim_indices)
# ax.plot(test.M_even*1E6, np.real(test.interferograms[2][4,:]),color="red",label="Shifted")

# ax.plot(test2.M_even*1E6, np.real(test2.interferograms[2][4,:]),color="blue",label="Shifted - Constant part only")
# ax.axvline(test2.M_even[delim_indices[0]]*1E6,color="gray")
# ax.axvline(test2.M_even[delim_indices[1]]*1E6,color="gray")
# ax.set_xlabel("Mirror displacement / µm")
# ax.set_ylabel("Second order interferogram (real part) / a.u.")
# ax.set_title("applyAveragesSift example")
# ax.legend()



""" Apodization examples (Asymmetric Blackman Harris and normal Blackman Harris)"""

# test = NanoFTIRData().read(filepath)
# test.applyAverageShift(mode = "all")

# fig, ax = plt.subplots(1,1)
# ax.plot(np.abs(test.interferograms[2][4,:]),color="black",label="Before Apodization")
# function = "asymmetric Blackman Harris"
# test.applyApodization(function=function,org_shift="indiv")
# x = np.linspace(0,1000,1000)
# ax.plot(np.linspace(0,1000,1000),apodization_function_handler(function, x, x[-1], L0=549)*np.max(np.abs(test.interferograms[2][4,:])),label="Apodization Function",color="orange")
# ax.plot(np.abs(test.interferograms[2][4,:]),label="After apodization")
# ax.set_xlabel("Mirror displacement index")
# ax.set_ylabel("Second order interferogram (amplitude) / a.u.")
# ax.legend()
# ax.set_title("Apodization example - Asymmetric Blackman Harris")


# test = NanoFTIRData().read(filepath)
# test.applyAverageShift(mode = "all")
# fig, ax = plt.subplots(1,1)
# roll_ind = -51
# ax.plot(np.abs(np.roll(test.interferograms[2][4,:],roll_ind)),color="black",label="Before Apodization, shifted by {}".format(roll_ind))
# function = "Blackman-Harris"
# test.applyApodization(function=function,org_shift="indiv")
# x = np.linspace(0,1000,1000)
# ax.plot(np.linspace(0,1000,1000),apodization_function_handler(function, x, x[-1])*np.max(np.abs(test.interferograms[2][4,:])),label="Apodization Function",color="orange")
# ax.plot(np.abs(np.roll(test.interferograms[2][4,:],roll_ind)),label="After apodization, shifted by {}".format(roll_ind))
# ax.set_xlabel("Mirror displacement index")
# ax.set_ylabel("Second order interferogram (amplitude) / a.u.")
# ax.legend()
# ax.set_title("Apodization example - Blackman-Harris 4-term")




""" Zero-filling and shift """
# test = NanoFTIRData().read(filepath)
# test.applyAverageShift(mode = "indiv",delims = [0,350])
# fig, ax = plt.subplots(1,1)
# ax.plot(test.M_even*1E6, np.real(test.interferograms[2][14,:]),color="black",label="original")
# test.applyZeroFillingThenShift(3, "indiv")
# ax.plot(test.M_even*1E6, np.real(test.interferograms[2][14,:]),color="red",label="Zero-filled and shifted")
# ax.set_title("Zero-Filling with factor 3 and shift to the edge")
# ax.set_xlabel("Mirror displacement / µm")
# ax.set_ylabel("Second order interferogram (real part) / a.u.")
# ax.legend()


""" ---------------------------------------------------------------------------------------------------+----------------------------- """
""" Comparison to neaspec's spectra calculation (non-referenced and referenced versions) """
order = 2
filepath_ifs = "data/2025-04-07 121036 Interferograms KN_LAO_STO_34 - 3UC - 90.9mA - 79nm.txt" #Filepath to the interferograms (library)
filepath_spec = "data/2025-04-07 121036 NF S KN_LAO_STO_34 - 3UC - 90.9mA - 79nm.txt" #Filepath to the spectra (neaspec)

libData = NanoFTIRData().read(filepath_ifs)
libData.defaultEval()

data = np.genfromtxt(filepath_spec,comments="#")[1:,:]
wvn = data[:,3]
data = data[:,4+2*order]*np.exp(1j*data[:,4+2*order+1])

#Non-referenced
figabs, axabs = plt.subplots(1,1)
figarg, axarg = plt.subplots(1,1)

axabs.plot(wvn,np.abs(data),label="Neaspec calculation",color="black")
axabs.plot(libData.x,np.abs(libData.spectrum_avg[order]),label="Library calculation",color="red")
axabs.legend()
axabs.set_xlim(450,1500)
axabs.set_ylim(0,2.7)

axarg.plot(wvn,np.angle(data),label="Neaspec calculation",color="black")
axarg.plot(libData.x,np.angle(libData.spectrum_avg[order]),label="Library calculation",color="red")
axarg.legend()
axarg.set_xlim(450,1500)

axabs.set_xlabel(r"Wavenumber / cm$^{-1}$")
axabs.set_ylabel(r"$S_{"+str(order)+r"}$ / a.u.")
axarg.set_xlabel(r"Wavenumber / cm$^{-1}$")
axarg.set_ylabel(r"$\varphi_{"+str(order)+r"}$ / rad")



# Referenced
filepath_ifs_ref = "data/2025-04-07 110534 Interferograms AuEvaporatedSubstrate_79nmTA_100mA.txt"
libData_ref = NanoFTIRData().read(filepath_ifs_ref)
libData_ref.defaultEval()
libData.ref = libData_ref

filepath_spec = "data/2025-04-07 110534 NF S AuEvaporatedSubstrate_79nmTA_100mA.txt"
data_ref = np.genfromtxt(filepath_spec,comments="#")[1:,:]
wvn_ref = data_ref[:,3]
data_ref = data_ref[:,4+2*order]*np.exp(1j*data_ref[:,4+2*order+1])

figabs, axabs = plt.subplots(1,1)
figarg, axarg = plt.subplots(1,1)

axabs.plot(wvn,np.abs(data/data_ref),label="Neaspec calculation",color="black")
axabs.plot(libData.x,np.abs(libData.getReferenced(order)),label="Library calculation",color="red")
axabs.legend()
axabs.set_xlim(450,1500)
axabs.set_ylim(0,1.2)

axarg.plot(wvn,np.angle(data/data_ref),label="Neaspec calculation",color="black")
axarg.plot(libData.x,np.angle(libData.getReferenced(order)),label="Library calculation",color="red")
axarg.legend()
axarg.set_xlim(450,1500)

axabs.set_xlabel(r"Wavenumber / cm$^{-1}$")
axabs.set_ylabel(r"$S_{"+str(order)+r"}/S_{"+str(order)+r",\mathrm{Au}}$")
axarg.set_xlabel(r"Wavenumber / cm$^{-1}$")
axarg.set_ylabel(r"$\varphi_{"+str(order)+r"}-\varphi_{"+str(order)+r",\mathrm{Au}}$ / rad")


""" ---------------------------------------------------------------------------------------------------+----------------------------- """
""" Comparison to neaspec's calculations - THz-TDS """

# order = 2
# filepath_ifs = "data/2025-04-10 161058 Interferograms IFX_Infineon_THz-TDS_160nmTA_RMTip_Hole6.txt"
# libData = THzTDSData().read(filepath_ifs)
# libData.defaultEval()

# filepath_spec = "data/2025-04-10 161058 THz S IFX_Infineon_THz-TDS_160nmTA_RMTip_Hole6.txt"
# data = np.genfromtxt(filepath_spec,comments="#")[1:,:]
# wvn = data[:,3]
# data = data[:,4+2*order]*np.exp(1j*data[:,4+2*order+1])

# figabs, axabs = plt.subplots(1,1)
# figarg, axarg = plt.subplots(1,1)

# axabs.plot(wvn,np.abs(data),label="Neaspec calculation",color="black")
# axabs.plot(libData.x,np.abs(libData.spectrum_avg[order]),label="Library calculation",color="red")
# axabs.legend()
# axabs.set_xlabel("Frequency / THz")
# axabs.set_ylabel(r"$S_{"+str(order)+r"}$ / a.u.")

# axarg.plot(wvn,np.angle(data),label="Neaspec calculation",color="black")
# axarg.plot(libData.x,np.angle(libData.spectrum_avg[order]),label="Library calculation",color="red")
# axarg.legend()

""" ---------------------------------------------------------------------------------------------------+----------------------------- """
libData.printHistory()







